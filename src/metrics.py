"""Metrics and statistical utilities for 2x2 Wh-Licensing and BLiMP SLOR evaluation."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from src.config import SLOT_INDICES
from src.model_utils import TLModel, tokenize_padded_batch


def extract_quadruple_scores_from_logits(
    logits_ni_pos: torch.Tensor,
    logits_ni_neg: torch.Tensor,
    logits_i_pos: torch.Tensor,
    logits_i_neg: torch.Tensor,
    post_gap_ids: torch.Tensor,
    obj_pronoun_id: int,
    punct_id: int,
) -> dict[str, np.ndarray]:
    """Compute per-example 2x2 Wh-Licensing, Gap-vs-Obj, and spillover scores.

    Args:
        logits_*: Float tensors of shape [N, seq_len, vocab_size].
        post_gap_ids: LongTensor of shape [N] with token ID of the post-gap adverb.
        obj_pronoun_id: Token ID of the contrastive object pronoun (e.g., " him").
        punct_id: Token ID of the sentence-final period (".").

    Returns:
        Dict of 1D numpy arrays of length N.
    """
    gap_verb_pos = SLOT_INDICES["gap_verb"]
    post_gap_pos = SLOT_INDICES["post_gap"]
    batch_idx = torch.arange(logits_ni_pos.shape[0], device=logits_ni_pos.device)
    post_gap_ids = post_gap_ids.to(logits_ni_pos.device)

    def _readouts(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lp_gap = F.log_softmax(logits[:, gap_verb_pos, :], dim=-1)
        lp_post_gap = lp_gap[batch_idx, post_gap_ids]
        lp_obj = lp_gap[:, obj_pronoun_id]
        lp_spill = F.log_softmax(logits[:, post_gap_pos, :], dim=-1)[:, punct_id]
        return lp_post_gap, lp_obj, lp_spill

    ni_p_pg, ni_p_obj, ni_p_sp = _readouts(logits_ni_pos)
    ni_n_pg, ni_n_obj, ni_n_sp = _readouts(logits_ni_neg)
    i_p_pg, i_p_obj, i_p_sp = _readouts(logits_i_pos)
    i_n_pg, i_n_obj, i_n_sp = _readouts(logits_i_neg)

    # Primary metric: Wh-Licensing = log P(post-gap | +Wh) - log P(post-gap | -Wh)
    wh_lic_ni = ni_p_pg - ni_n_pg
    wh_lic_i = i_p_pg - i_n_pg
    island_effect = wh_lic_ni - wh_lic_i

    # Secondary metric: log P(post-gap) - log P(" him")
    gvo_ni_pos = ni_p_pg - ni_p_obj
    gvo_ni_neg = ni_n_pg - ni_n_obj
    gvo_i_pos = i_p_pg - i_p_obj
    gvo_i_neg = i_n_pg - i_n_obj

    gvo_wh_lic_ni = gvo_ni_pos - gvo_ni_neg
    gvo_wh_lic_i = gvo_i_pos - gvo_i_neg
    gvo_island_effect = gvo_wh_lic_ni - gvo_wh_lic_i

    # Spillover readout at post_gap predicting "." (sensitive to patching at post_gap)
    spill_wh_lic_ni = ni_p_sp - ni_n_sp
    spill_wh_lic_i = i_p_sp - i_n_sp
    spill_island_effect = spill_wh_lic_ni - spill_wh_lic_i

    # Region total (post_gap + ".")
    region_wh_lic_ni = (ni_p_pg + ni_p_sp) - (ni_n_pg + ni_n_sp)
    region_wh_lic_i = (i_p_pg + i_p_sp) - (i_n_pg + i_n_sp)
    region_island_effect = region_wh_lic_ni - region_wh_lic_i

    out = {
        "lp_post_gap_ni_pos": ni_p_pg,
        "lp_post_gap_ni_neg": ni_n_pg,
        "lp_post_gap_i_pos": i_p_pg,
        "lp_post_gap_i_neg": i_n_pg,
        "wh_lic_ni": wh_lic_ni,
        "wh_lic_i": wh_lic_i,
        "island_effect": island_effect,
        "gvo_ni_pos": gvo_ni_pos,
        "gvo_ni_neg": gvo_ni_neg,
        "gvo_i_pos": gvo_i_pos,
        "gvo_i_neg": gvo_i_neg,
        "gvo_wh_lic_ni": gvo_wh_lic_ni,
        "gvo_wh_lic_i": gvo_wh_lic_i,
        "gvo_island_effect": gvo_island_effect,
        "spill_wh_lic_ni": spill_wh_lic_ni,
        "spill_wh_lic_i": spill_wh_lic_i,
        "spill_island_effect": spill_island_effect,
        "region_wh_lic_ni": region_wh_lic_ni,
        "region_wh_lic_i": region_wh_lic_i,
        "region_island_effect": region_island_effect,
    }
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in out.items()}


def extract_single_condition_scores(
    logits_pos: torch.Tensor,
    logits_neg: torch.Tensor,
    post_gap_ids: torch.Tensor,
    obj_pronoun_id: int,
    punct_id: int,
) -> dict[str, np.ndarray]:
    """Compute Wh-Licensing, Gap-vs-Obj, and spillover for a single (+Wh, -Wh) pair."""
    gap_verb_pos = SLOT_INDICES["gap_verb"]
    post_gap_pos = SLOT_INDICES["post_gap"]
    batch_idx = torch.arange(logits_pos.shape[0], device=logits_pos.device)
    post_gap_ids = post_gap_ids.to(logits_pos.device)

    lp_gap_pos = F.log_softmax(logits_pos[:, gap_verb_pos, :], dim=-1)
    lp_gap_neg = F.log_softmax(logits_neg[:, gap_verb_pos, :], dim=-1)

    p_pg = lp_gap_pos[batch_idx, post_gap_ids]
    n_pg = lp_gap_neg[batch_idx, post_gap_ids]
    p_obj = lp_gap_pos[:, obj_pronoun_id]
    n_obj = lp_gap_neg[:, obj_pronoun_id]

    p_sp = F.log_softmax(logits_pos[:, post_gap_pos, :], dim=-1)[:, punct_id]
    n_sp = F.log_softmax(logits_neg[:, post_gap_pos, :], dim=-1)[:, punct_id]

    return {
        "wh_lic": (p_pg - n_pg).detach().cpu().numpy().astype(np.float64),
        "gvo_pos": (p_pg - p_obj).detach().cpu().numpy().astype(np.float64),
        "gvo_wh_lic": ((p_pg - p_obj) - (n_pg - n_obj)).detach().cpu().numpy().astype(np.float64),
        "spill_wh_lic": (p_sp - n_sp).detach().cpu().numpy().astype(np.float64),
        "region_wh_lic": ((p_pg + p_sp) - (n_pg + n_sp)).detach().cpu().numpy().astype(np.float64),
    }


def compute_sentence_logprobs_and_slor(
    model: TLModel,
    sentences: Sequence[str],
    unigram_logprobs: torch.Tensor | None = None,
    fwd_hooks: list[tuple[str, Callable]] | None = None,
    batch_size: int = 32,
    word_unigram: Any | None = None,
) -> dict[str, np.ndarray]:
    """Compute sentence total log-prob and SLOR under gpt2-small with optional hooks.

    When `word_unigram` (BrownWordUnigram from Step 1) is provided, `slor` uses Step 1's
    exact word-level Brown SLOR:
        SLOR(s) = (log P_LM(s | BOS) - log P_uni_brown(s)) / N_words
    and if `unigram_logprobs` (BPE token unigrams) is also provided, BPE-SLOR is returned
    under `slor_bpe`. When only `unigram_logprobs` is provided (legacy mode), `slor` uses
    BPE-SLOR for full backward compatibility.
    """
    if word_unigram is None and unigram_logprobs is None:
        raise ValueError("Provide at least one of `word_unigram` or `unigram_logprobs`")

    unigram_lp = unigram_logprobs.to(model.cfg.device) if unigram_logprobs is not None else None
    total_lps: list[float] = []
    mean_lps: list[float] = []
    slors_word: list[float] = []
    slors_bpe: list[float] = []
    tok_lens: list[int] = []
    word_lens: list[int] = []

    with torch.no_grad():
        for start in range(0, len(sentences), batch_size):
            batch_sents = sentences[start : start + batch_size]
            tokens, lengths = tokenize_padded_batch(model, batch_sents, prepend_bos=True)

            if fwd_hooks:
                logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
            else:
                logits = model(tokens)

            # log P(tokens[:, 1:] | tokens[:, :-1]) in float32 (matching Step 1 slor.py)
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            target_tokens = tokens[:, 1:]
            token_lps = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
            uni_lps = unigram_lp[target_tokens] if unigram_lp is not None else None

            for i, seq_len in enumerate(lengths):
                n_sent_tokens = seq_len - 1  # exclude BOS
                sent_lp = float(token_lps[i, :n_sent_tokens].sum().item())
                total_lps.append(sent_lp)
                mean_lps.append(sent_lp / max(n_sent_tokens, 1))
                tok_lens.append(n_sent_tokens)

                if uni_lps is not None:
                    sent_uni_bpe = float(uni_lps[i, :n_sent_tokens].sum().item())
                    slors_bpe.append((sent_lp - sent_uni_bpe) / max(n_sent_tokens, 1))

                if word_unigram is not None:
                    uni_lp_w, n_words, _ = word_unigram.sentence_logprob(batch_sents[i])
                    slors_word.append((sent_lp - uni_lp_w) / max(n_words, 1))
                    word_lens.append(n_words)

    out: dict[str, np.ndarray] = {
        "total_logprob": np.array(total_lps, dtype=np.float64),
        "mean_logprob": np.array(mean_lps, dtype=np.float64),
        "token_len": np.array(tok_lens, dtype=np.int64),
    }
    if word_unigram is not None:
        out["slor"] = np.array(slors_word, dtype=np.float64)
        out["word_len"] = np.array(word_lens, dtype=np.int64)
        if slors_bpe:
            out["slor_bpe"] = np.array(slors_bpe, dtype=np.float64)
    else:
        out["slor"] = np.array(slors_bpe, dtype=np.float64)
    return out


def bootstrap_ci(
    values: np.ndarray | Sequence[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute sample mean, std, SE, and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "se": float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(n),
    }


def paired_ttest_summary(a: np.ndarray, b: np.ndarray | None = None) -> dict[str, float]:
    """Compute one-sample (if b is None) or paired two-sample t-test summary."""
    arr_a = np.asarray(a, dtype=np.float64)
    if b is None:
        diff = arr_a
    else:
        diff = arr_a - np.asarray(b, dtype=np.float64)
    t_stat, p_val = stats.ttest_1samp(diff, 0.0)
    return {
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "frac_positive": float((diff > 0).mean()),
    }
