"""Stage 3.3: Cross-Island Transfer via Mean Ablation on Step 1 & BLiMP Benchmarks (H_causal vs. H_ling)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.config import PRIMARY_K, SEED
from src.metrics import bootstrap_ci, compute_sentence_logprobs_and_slor
from src.model_utils import TLModel, tokenize_padded_batch
from src.patching.topk_patching import sample_layer_matched_random_heads, sample_random_heads


@dataclass
class PreTokenizedBatches:
    """Length-bucketed pre-tokenized batches & pre-computed unigram terms for fast mean ablation."""

    batches: list[tuple[torch.Tensor, list[int], list[int]]]  # (tokens_cpu, lengths, orig_indices)
    n_sents: int
    word_uni_lps: np.ndarray | None
    word_counts: np.ndarray | None
    bpe_uni_sums: np.ndarray | None
    tok_counts: np.ndarray


def prepare_pretokenized_sentences(
    model: TLModel,
    sentences: Sequence[str],
    batch_size: int = 128,
    word_unigram: Any | None = None,
    unigram_logprobs: torch.Tensor | None = None,
) -> PreTokenizedBatches:
    """Tokenize once, sort by length into tight padded batches, and precompute unigram sums."""
    pad_id = int(model.tokenizer.eos_token_id)
    tok_lists: list[list[int]] = []
    for sent in sentences:
        tok_lists.append(model.to_tokens(sent, prepend_bos=True)[0].tolist())

    n = len(sentences)
    tok_counts = np.array([len(t) - 1 for t in tok_lists], dtype=np.int64)

    word_uni_lps: np.ndarray | None = None
    word_counts: np.ndarray | None = None
    if word_unigram is not None:
        w_lps = np.empty(n, dtype=np.float64)
        w_cnts = np.empty(n, dtype=np.int64)
        for i, s in enumerate(sentences):
            lp, nw, _ = word_unigram.sentence_logprob(s)
            w_lps[i] = lp
            w_cnts[i] = nw
        word_uni_lps = w_lps
        word_counts = w_cnts

    bpe_uni_sums: np.ndarray | None = None
    if unigram_logprobs is not None:
        uni_cpu = unigram_logprobs.detach().cpu().numpy().astype(np.float64)
        bpe_uni_sums = np.array([float(uni_cpu[t[1:]].sum()) for t in tok_lists], dtype=np.float64)

    # Sort indices by token length to minimize padding overhead
    order = sorted(range(n), key=lambda i: len(tok_lists[i]))
    batches: list[tuple[torch.Tensor, list[int], list[int]]] = []
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        lens = [len(tok_lists[i]) for i in idxs]
        max_len = max(lens)
        padded = [tok_lists[i] + [pad_id] * (max_len - len(tok_lists[i])) for i in idxs]
        tok_tensor = torch.tensor(padded, dtype=torch.long)
        batches.append((tok_tensor, lens, idxs))

    return PreTokenizedBatches(
        batches=batches,
        n_sents=n,
        word_uni_lps=word_uni_lps,
        word_counts=word_counts,
        bpe_uni_sums=bpe_uni_sums,
        tok_counts=tok_counts,
    )


def score_pretokenized_sentences(
    model: TLModel,
    pretok: PreTokenizedBatches,
    fwd_hooks: list[tuple[str, Callable]] | None = None,
) -> dict[str, np.ndarray]:
    """Run forward passes on length-bucketed pre-tokenized sentences and return log-probs & SLOR."""
    device = model.cfg.device
    total_lps = np.empty(pretok.n_sents, dtype=np.float64)

    with torch.inference_mode():
        for tok_cpu, lengths, orig_idxs in pretok.batches:
            tokens = tok_cpu.to(device)
            if fwd_hooks:
                logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
            else:
                logits = model(tokens)
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            target_tokens = tokens[:, 1:]
            token_lps = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)

            # Vectorized length mask on device -> single CPU transfer per batch
            max_t = token_lps.shape[1]
            lens_t = torch.tensor([l - 1 for l in lengths], device=device).unsqueeze(1)
            mask = torch.arange(max_t, device=device).unsqueeze(0) < lens_t
            sums = (token_lps * mask).sum(dim=1).cpu().numpy()
            for j, orig_i in enumerate(orig_idxs):
                total_lps[orig_i] = float(sums[j])

    out: dict[str, np.ndarray] = {
        "total_logprob": total_lps,
        "mean_logprob": total_lps / np.maximum(pretok.tok_counts, 1),
        "token_len": pretok.tok_counts,
    }
    if pretok.word_uni_lps is not None and pretok.word_counts is not None:
        out["slor"] = (total_lps - pretok.word_uni_lps) / np.maximum(pretok.word_counts, 1)
        out["word_len"] = pretok.word_counts
        if pretok.bpe_uni_sums is not None:
            out["slor_bpe"] = (total_lps - pretok.bpe_uni_sums) / np.maximum(pretok.tok_counts, 1)
    elif pretok.bpe_uni_sums is not None:
        out["slor"] = (total_lps - pretok.bpe_uni_sums) / np.maximum(pretok.tok_counts, 1)
    else:
        raise ValueError("PreTokenizedBatches missing both word_unigram and unigram_logprobs")
    return out


def evaluate_pretokenized_pairs_with_mean_ablation(
    model: TLModel,
    good_pretok: PreTokenizedBatches,
    bad_pretok: PreTokenizedBatches,
    heads_to_ablate: Sequence[tuple[int, int]],
    head_means: torch.Tensor,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fast exact mean-ablation evaluation using pre-tokenized length-bucketed batches."""
    hooks = build_mean_ablation_hooks(heads_to_ablate, head_means, device=model.cfg.device)
    good_res = score_pretokenized_sentences(model, good_pretok, fwd_hooks=hooks)
    bad_res = score_pretokenized_sentences(model, bad_pretok, fwd_hooks=hooks)

    delta_lp = good_res["total_logprob"] - bad_res["total_logprob"]
    delta_slor = good_res["slor"] - bad_res["slor"]

    out: dict[str, Any] = {
        "n_pairs": good_pretok.n_sents,
        "acc_logprob": float((delta_lp > 0).mean()),
        "acc_slor": float((delta_slor > 0).mean()),
        "delta_slor": bootstrap_ci(delta_slor, seed=seed),
        "delta_logprob": bootstrap_ci(delta_lp, seed=seed),
    }
    if "slor_bpe" in good_res:
        delta_slor_bpe = good_res["slor_bpe"] - bad_res["slor_bpe"]
        out["acc_slor_bpe"] = float((delta_slor_bpe > 0).mean())
        out["delta_slor_bpe"] = bootstrap_ci(delta_slor_bpe, seed=seed)
    return out


def compute_head_means(
    model: TLModel,
    reference_sentences: Sequence[str],
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute per-(layer, head) mean hook_z vector over all non-BOS, non-padding tokens.

    Returns:
        FloatTensor of shape [n_layers, n_heads, d_head] on CPU.
    """
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    d_head = int(model.cfg.d_head)
    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(n_layers)]
    z_set = set(z_hooks)
    sums = torch.zeros((n_layers, n_heads, d_head), dtype=torch.float64)
    total_tokens = 0

    with torch.no_grad():
        for start in range(0, len(reference_sentences), batch_size):
            batch_sents = reference_sentences[start : start + batch_size]
            tokens, lengths = tokenize_padded_batch(model, batch_sents, prepend_bos=True)
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name in z_set,
                return_type=None,
            )
            for b_idx, seq_len in enumerate(lengths):
                if seq_len <= 1:
                    continue
                total_tokens += seq_len - 1
                for l in range(n_layers):
                    # Exclude BOS (pos 0) and trailing padding (>= seq_len)
                    z_slice = cache[f"blocks.{l}.attn.hook_z"][b_idx, 1:seq_len, :, :]
                    sums[l] += z_slice.sum(dim=0).detach().cpu().double()

    if total_tokens == 0:
        raise ValueError("No non-BOS tokens found in reference_sentences")
    return (sums / float(total_tokens)).float()


def build_mean_ablation_hooks(
    heads_to_ablate: Sequence[tuple[int, int]],
    head_means: torch.Tensor,
    device: str | torch.device,
) -> list[tuple[str, Callable]]:
    """Build forward hooks replacing non-BOS hook_z activations with precomputed head means."""
    if not heads_to_ablate:
        return []
    means_dev = head_means.to(device)
    by_layer: dict[int, list[int]] = {}
    for l, h in heads_to_ablate:
        by_layer.setdefault(int(l), []).append(int(h))

    hooks: list[tuple[str, Callable]] = []
    for layer, head_list in sorted(by_layer.items()):
        hook_name = f"blocks.{layer}.attn.hook_z"
        layer_means = means_dev[layer, head_list, :]  # [n_h, d_head]

        def _ablate(
            act: torch.Tensor,
            hook: Any,
            _hl: list[int] = head_list,
            _lm: torch.Tensor = layer_means,
        ) -> torch.Tensor:
            out = act.clone()
            # Keep BOS (pos 0) intact as attention sink; ablate all sentence tokens
            out[:, 1:, _hl, :] = _lm.unsqueeze(0).unsqueeze(0)
            return out

        hooks.append((hook_name, _ablate))
    return hooks


def evaluate_blimp_with_mean_ablation(
    model: TLModel,
    pairs: Sequence[dict[str, str]],
    unigram_logprobs: torch.Tensor | None,
    heads_to_ablate: Sequence[tuple[int, int]],
    head_means: torch.Tensor,
    batch_size: int = 32,
    seed: int = SEED,
    word_unigram: Any | None = None,
) -> dict[str, Any]:
    """Evaluate minimal-pair Accuracy (log-prob & SLOR) and Delta-SLOR under mean ablation."""
    good_sents = [p["sentence_good"] for p in pairs]
    bad_sents = [p["sentence_bad"] for p in pairs]
    hooks = build_mean_ablation_hooks(heads_to_ablate, head_means, device=model.cfg.device)

    good_res = compute_sentence_logprobs_and_slor(
        model,
        good_sents,
        unigram_logprobs=unigram_logprobs,
        fwd_hooks=hooks,
        batch_size=batch_size,
        word_unigram=word_unigram,
    )
    bad_res = compute_sentence_logprobs_and_slor(
        model,
        bad_sents,
        unigram_logprobs=unigram_logprobs,
        fwd_hooks=hooks,
        batch_size=batch_size,
        word_unigram=word_unigram,
    )

    delta_lp = good_res["total_logprob"] - bad_res["total_logprob"]
    delta_slor = good_res["slor"] - bad_res["slor"]

    acc_lp = float((delta_lp > 0).mean())
    acc_slor = float((delta_slor > 0).mean())

    out: dict[str, Any] = {
        "n_pairs": len(pairs),
        "acc_logprob": acc_lp,
        "acc_slor": acc_slor,
        "delta_slor": bootstrap_ci(delta_slor, seed=seed),
        "delta_logprob": bootstrap_ci(delta_lp, seed=seed),
    }
    if "slor_bpe" in good_res:
        delta_slor_bpe = good_res["slor_bpe"] - bad_res["slor_bpe"]
        out["acc_slor_bpe"] = float((delta_slor_bpe > 0).mean())
        out["delta_slor_bpe"] = bootstrap_ci(delta_slor_bpe, seed=seed)
    return out


def _null_drop_stats(obs_drop: float, null_drops: Sequence[float]) -> dict[str, float]:
    """Summarize null distribution for drops (more negative = stronger disruption)."""
    arr = np.asarray(null_drops, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    z = float((obs_drop - arr.mean()) / std) if std > 1e-8 else 0.0
    # One-sided empirical p-value: fraction of random trials causing >= as large a drop (<= obs_drop)
    p_val = float((np.sum(arr <= obs_drop) + 1) / (len(arr) + 1))
    return {
        "mean": float(arr.mean()),
        "std": std,
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "z_score": z,
        "p_value_more_disruptive": p_val,
    }


def _pack_ablation_entry(
    ev: dict[str, Any],
    base_acc_lp: float,
    base_acc_slor: float,
    base_dslor: float,
    rand_drops: dict[str, list[float]] | None = None,
    lm_drops: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    drop_lp = float(ev["acc_logprob"] - base_acc_lp)
    drop_slor_acc = float(ev["acc_slor"] - base_acc_slor)
    drop_dslor = float(ev["delta_slor"]["mean"] - base_dslor)
    out: dict[str, Any] = {
        **ev,
        "drop_acc_logprob": drop_lp,
        "drop_acc_slor": drop_slor_acc,
        "drop_delta_slor": drop_dslor,
    }
    if rand_drops is not None:
        out["vs_random"] = {
            "drop_acc_logprob": _null_drop_stats(drop_lp, rand_drops["acc_lp"]),
            "drop_acc_slor": _null_drop_stats(drop_slor_acc, rand_drops["acc_slor"]),
            "drop_delta_slor": _null_drop_stats(drop_dslor, rand_drops["dslor"]),
        }
    if lm_drops is not None:
        out["vs_layer_matched"] = {
            "drop_acc_logprob": _null_drop_stats(drop_lp, lm_drops["acc_lp"]),
            "drop_acc_slor": _null_drop_stats(drop_slor_acc, lm_drops["acc_slor"]),
            "drop_delta_slor": _null_drop_stats(drop_dslor, lm_drops["dslor"]),
        }
    return out


def run_stage3_3_cross_island_transfer(
    model: TLModel,
    blimp_datasets: dict[str, Sequence[dict[str, str]]],
    unigram_logprobs: torch.Tensor | None,
    head_means: torch.Tensor,
    ranked_heads_dict: dict[str, Sequence[tuple[int, int]]],
    h_ling_rankings_dict: dict[str, Sequence[tuple[int, int]]] | None = None,
    full_significant_sets: dict[str, Sequence[tuple[int, int]]] | None = None,
    ks: Sequence[int] = (5, 10, 15, 20),
    n_random_primary: int = 30,
    n_random_other: int = 15,
    batch_size: int = 64,
    seed: int = SEED,
    alt_head_means: torch.Tensor | None = None,
    word_unigram: Any | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run Stage 3.3 mean ablation transfer across all Step 1 / BLiMP island & control paradigms."""
    rng = np.random.default_rng(seed)
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)

    combined_heads = [(int(l), int(h)) for l, h in ranked_heads_dict["combined"]]
    blocking_heads = [(int(l), int(h)) for l, h in ranked_heads_dict.get("blocking", combined_heads)]
    rescuing_heads = [(int(l), int(h)) for l, h in ranked_heads_dict.get("rescuing", combined_heads)]

    h_ling_clean: dict[str, list[tuple[int, int]]] = {}
    if h_ling_rankings_dict:
        for name, hlist in h_ling_rankings_dict.items():
            h_ling_clean[name] = [(int(l), int(h)) for l, h in hlist]

    # Pre-sample shared random & layer-matched head subsets per k so comparisons across
    # paradigms use the exact same random head draws
    random_draws: dict[int, list[list[tuple[int, int]]]] = {}
    lm_hc_draws: dict[int, list[list[tuple[int, int]]]] = {}
    for k in ks:
        n_trials = n_random_primary if k == PRIMARY_K else n_random_other
        random_draws[k] = [sample_random_heads(k, rng, n_layers=n_layers, n_heads=n_heads) for _ in range(n_trials)]
        lm_hc_draws[k] = [
            sample_layer_matched_random_heads(combined_heads[:k], rng, n_heads=n_heads) for _ in range(n_trials)
        ]

    # At primary k=10, also sample layer-matched controls for the primary Step 2B H_ling set (fa_t)
    lm_hl_fa_draws_k10: list[list[tuple[int, int]]] = []
    if "h_ling_fa_t" in h_ling_clean:
        lm_hl_fa_draws_k10 = [
            sample_layer_matched_random_heads(h_ling_clean["h_ling_fa_t"][:PRIMARY_K], rng, n_heads=n_heads)
            for _ in range(n_random_primary)
        ]

    # Pre-sample size-matched random draws for full Holm-significant Step 2B sets
    full_sig_rand_draws: dict[str, list[list[tuple[int, int]]]] = {}
    if full_significant_sets:
        for fs_name, fs_heads in full_significant_sets.items():
            k_fs = len(fs_heads)
            if k_fs > 0:
                full_sig_rand_draws[fs_name] = [
                    sample_random_heads(k_fs, rng, n_layers=n_layers, n_heads=n_heads)
                    for _ in range(n_random_other)
                ]

    # Primary H_ling sets swept across ALL ks vs extra sets evaluated at primary k=10
    sweep_h_ling_keys = [
        k for k in ("h_ling_fa_t", "h_ling_fa_diff", "h_ling_shared_all3", "h_ling_cnp_t", "h_ling_wh_t")
        if k in h_ling_clean
    ]
    k10_extra_h_ling_keys = [
        k for k in ("h_ling_fa_bad_gt_good", "h_ling_quad_decl")
        if k in h_ling_clean
    ]

    paradigm_results: dict[str, Any] = {}
    for p_label, pairs in blimp_datasets.items():
        if show_progress:
            print(f"[Stage 3.3] Evaluating paradigm: {p_label} ({len(pairs)} pairs)")

        good_pretok = prepare_pretokenized_sentences(
            model, [p["sentence_good"] for p in pairs],
            batch_size=batch_size, word_unigram=word_unigram, unigram_logprobs=unigram_logprobs,
        )
        bad_pretok = prepare_pretokenized_sentences(
            model, [p["sentence_bad"] for p in pairs],
            batch_size=batch_size, word_unigram=word_unigram, unigram_logprobs=unigram_logprobs,
        )

        def _eval_once(heads: Sequence[tuple[int, int]], means_t: torch.Tensor = head_means) -> dict[str, Any]:
            return evaluate_pretokenized_pairs_with_mean_ablation(
                model, good_pretok, bad_pretok, heads, means_t, seed=seed
            )

        baseline = _eval_once([])
        base_acc_lp = baseline["acc_logprob"]
        base_acc_slor = baseline["acc_slor"]
        base_dslor = baseline["delta_slor"]["mean"]

        def _eval_draws(draws: list[list[tuple[int, int]]], desc: str) -> dict[str, list[float]]:
            d_lp, d_slor_acc, d_dslor = [], [], []
            it = tqdm(draws, desc=desc, leave=False) if show_progress else draws
            for hset in it:
                ev = _eval_once(hset)
                d_lp.append(ev["acc_logprob"] - base_acc_lp)
                d_slor_acc.append(ev["acc_slor"] - base_acc_slor)
                d_dslor.append(ev["delta_slor"]["mean"] - base_dslor)
            return {"acc_lp": d_lp, "acc_slor": d_slor_acc, "dslor": d_dslor}

        by_k: list[dict[str, Any]] = []
        for k in ks:
            target_eval = _eval_once(combined_heads[:k])
            obs_drop_acc_lp = target_eval["acc_logprob"] - base_acc_lp
            obs_drop_acc_slor = target_eval["acc_slor"] - base_acc_slor
            obs_drop_dslor = target_eval["delta_slor"]["mean"] - base_dslor

            r_drops = _eval_draws(random_draws[k], f"{p_label} random k={k}")
            lm_drops = _eval_draws(lm_hc_draws[k], f"{p_label} lm-hc k={k}")

            lm_hl_drops = None
            if k == PRIMARY_K and lm_hl_fa_draws_k10:
                lm_hl_drops = _eval_draws(lm_hl_fa_draws_k10, f"{p_label} lm-hling k={k}")

            entry: dict[str, Any] = {
                "k": int(k),
                "heads": [[l, h] for l, h in combined_heads[:k]],
                "h_causal": {
                    **target_eval,
                    "drop_acc_logprob": float(obs_drop_acc_lp),
                    "drop_acc_slor": float(obs_drop_acc_slor),
                    "drop_delta_slor": float(obs_drop_dslor),
                },
                "random_control": {
                    "n_trials": len(random_draws[k]),
                    "drop_acc_logprob": _null_drop_stats(obs_drop_acc_lp, r_drops["acc_lp"]),
                    "drop_acc_slor": _null_drop_stats(obs_drop_acc_slor, r_drops["acc_slor"]),
                    "drop_delta_slor": _null_drop_stats(obs_drop_dslor, r_drops["dslor"]),
                },
                "layer_matched_control": {
                    "n_trials": len(lm_hc_draws[k]),
                    "drop_acc_logprob": _null_drop_stats(obs_drop_acc_lp, lm_drops["acc_lp"]),
                    "drop_acc_slor": _null_drop_stats(obs_drop_acc_slor, lm_drops["acc_slor"]),
                    "drop_delta_slor": _null_drop_stats(obs_drop_dslor, lm_drops["dslor"]),
                },
            }

            # Evaluate Step 2B H_ling rankings across all ks
            if sweep_h_ling_keys:
                entry["h_ling_ablations"] = {}
                for hl_name in sweep_h_ling_keys:
                    hl_heads = h_ling_clean[hl_name][:k]
                    hl_eval = _eval_once(hl_heads)
                    lm_for_this = lm_hl_drops if (hl_name == "h_ling_fa_t" and lm_hl_drops is not None) else None
                    packed = _pack_ablation_entry(
                        hl_eval, base_acc_lp, base_acc_slor, base_dslor,
                        rand_drops=r_drops, lm_drops=lm_for_this,
                    )
                    packed["heads"] = [[l, h] for l, h in hl_heads]
                    entry["h_ling_ablations"][hl_name] = packed

            # Extra diagnostics at primary k=10
            if k == PRIMARY_K:
                blk_eval = _eval_once(blocking_heads[:k])
                rsc_eval = _eval_once(rescuing_heads[:k])
                entry["h_causal_blocking_only"] = _pack_ablation_entry(
                    blk_eval, base_acc_lp, base_acc_slor, base_dslor, rand_drops=r_drops, lm_drops=lm_drops
                )
                entry["h_causal_rescuing_only"] = _pack_ablation_entry(
                    rsc_eval, base_acc_lp, base_acc_slor, base_dslor, rand_drops=r_drops, lm_drops=lm_drops
                )
                if alt_head_means is not None:
                    alt_eval = _eval_once(combined_heads[:k], means_t=alt_head_means)
                    entry["h_causal_blimp_ref_means"] = _pack_ablation_entry(
                        alt_eval, base_acc_lp, base_acc_slor, base_dslor
                    )
                if k10_extra_h_ling_keys:
                    entry.setdefault("h_ling_ablations", {})
                    for hl_name in k10_extra_h_ling_keys:
                        hl_heads = h_ling_clean[hl_name][:k]
                        hl_eval = _eval_once(hl_heads)
                        packed = _pack_ablation_entry(
                            hl_eval, base_acc_lp, base_acc_slor, base_dslor, rand_drops=r_drops
                        )
                        packed["heads"] = [[l, h] for l, h in hl_heads]
                        entry["h_ling_ablations"][hl_name] = packed

            by_k.append(entry)

        # Full Holm-significant Step 2B set ablations
        full_sig_out: dict[str, Any] = {}
        if full_significant_sets:
            for fs_name, fs_heads_raw in full_significant_sets.items():
                fs_heads = [(int(l), int(h)) for l, h in fs_heads_raw]
                if not fs_heads:
                    continue
                fs_eval = _eval_once(fs_heads)
                fs_r_drops = _eval_draws(full_sig_rand_draws[fs_name], f"{p_label} rand-{len(fs_heads)}")
                packed = _pack_ablation_entry(
                    fs_eval, base_acc_lp, base_acc_slor, base_dslor, rand_drops=fs_r_drops
                )
                packed["n_heads"] = len(fs_heads)
                full_sig_out[fs_name] = packed

        paradigm_results[p_label] = {
            "baseline": baseline,
            "ablations_by_k": by_k,
            "full_significant_ablations": full_sig_out,
        }

    return {
        "primary_k": PRIMARY_K,
        "seed": int(seed),
        "slor_metric": "step1_brown_word_slor" if word_unigram is not None else "wikitext2_bpe_slor",
        "paradigms": paradigm_results,
    }
