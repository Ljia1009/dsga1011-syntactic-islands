"""Stage 2A: Causal Localization of Attention Heads (H_causal) via Activation Patching.

Runs paired 2x2 activation patching on head outputs (blocks.{l}.attn.hook_z) across:
  - Blocking direction (Island -> Non-Island: reduces Wh-Licensing)
  - Rescuing direction (Non-Island -> Island: restores Wh-Licensing)
  - Global (all positions) and position-resolved across KEY_PATCH_POSITIONS.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm import tqdm

from src.config import KEY_PATCH_POSITIONS, SLOT_INDICES, STEP1_CORE_SUBORDINATORS
from src.data.quadruples import AdjunctQuadruple, quadruples_to_token_tensors
from src.metrics import extract_quadruple_scores_from_logits, extract_single_condition_scores
from src.model_utils import TLModel


def cache_hook_tensors(
    model: TLModel,
    tokens: torch.Tensor,
    hook_names: Sequence[str],
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Run model in batches and return concatenated cached activations on CPU."""
    hook_set = set(hook_names)
    chunks: dict[str, list[torch.Tensor]] = {name: [] for name in hook_names}
    with torch.no_grad():
        for start in range(0, tokens.shape[0], batch_size):
            batch = tokens[start : start + batch_size]
            _, cache = model.run_with_cache(
                batch,
                names_filter=lambda name: name in hook_set,
                return_type=None,
            )
            for name in hook_names:
                chunks[name].append(cache[name].detach().cpu())
    return {name: torch.cat(chunks[name], dim=0) for name in hook_names}


def evaluate_clean_quadruples(
    model: TLModel,
    token_bundle: dict[str, Any],
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Run clean forward passes on all 4 conditions and compute baseline metrics."""
    ni_pos = token_bundle["ni_pos"]
    ni_neg = token_bundle["ni_neg"]
    i_pos = token_bundle["i_pos"]
    i_neg = token_bundle["i_neg"]
    n = ni_pos.shape[0]

    logits_chunks = {"ni_pos": [], "ni_neg": [], "i_pos": [], "i_neg": []}
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            logits_chunks["ni_pos"].append(model(ni_pos[start:end]).cpu())
            logits_chunks["ni_neg"].append(model(ni_neg[start:end]).cpu())
            logits_chunks["i_pos"].append(model(i_pos[start:end]).cpu())
            logits_chunks["i_neg"].append(model(i_neg[start:end]).cpu())

    return extract_quadruple_scores_from_logits(
        logits_ni_pos=torch.cat(logits_chunks["ni_pos"], dim=0),
        logits_ni_neg=torch.cat(logits_chunks["ni_neg"], dim=0),
        logits_i_pos=torch.cat(logits_chunks["i_pos"], dim=0),
        logits_i_neg=torch.cat(logits_chunks["i_neg"], dim=0),
        post_gap_ids=token_bundle["post_gap_ids"].cpu(),
        obj_pronoun_id=int(token_bundle["obj_pronoun_id"]),
        punct_id=int(token_bundle["punct_id"]),
    )


def eval_paired_patched_run(
    model: TLModel,
    base_pos: torch.Tensor,
    base_neg: torch.Tensor,
    post_gap_ids: torch.Tensor,
    obj_pronoun_id: int,
    punct_id: int,
    hooks_for_slice: Callable[[int, int], list[tuple[str, Callable]]],
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Run a paired (+Wh, -Wh) forward pass with batch-sliced hooks.

    In each mini-batch [start:end] of size b, passes cat([base_pos, base_neg], dim=0)
    of size 2*b so hooks can patch +Wh and -Wh simultaneously in one forward pass.
    """
    n = base_pos.shape[0]
    acc: dict[str, list[np.ndarray]] = {}
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = end - start
            tokens_2b = torch.cat([base_pos[start:end], base_neg[start:end]], dim=0)
            fwd_hooks = hooks_for_slice(start, end)
            logits_2b = model.run_with_hooks(tokens_2b, fwd_hooks=fwd_hooks)
            scores = extract_single_condition_scores(
                logits_pos=logits_2b[:b],
                logits_neg=logits_2b[b:],
                post_gap_ids=post_gap_ids[start:end],
                obj_pronoun_id=obj_pronoun_id,
                punct_id=punct_id,
            )
            for k, v in scores.items():
                acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v, axis=0) for k, v in acc.items()}


def make_head_z_patch_hooks_builder(
    donor_pos_cache: dict[str, torch.Tensor],
    donor_neg_cache: dict[str, torch.Tensor],
    heads: Sequence[tuple[int, int]],
    positions: Sequence[int] | None = None,
    device: str | torch.device = "cpu",
) -> Callable[[int, int], list[tuple[str, Callable]]]:
    """Build a slice-aware hook list patching hook_z for `heads` at `positions` (or all)."""
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(int(layer), []).append(int(head))

    pos_idx = list(positions) if positions is not None else None

    def _builder(start: int, end: int) -> list[tuple[str, Callable]]:
        hooks: list[tuple[str, Callable]] = []
        for layer, head_list in by_layer.items():
            hook_name = f"blocks.{layer}.attn.hook_z"
            donor_2b = torch.cat(
                [donor_pos_cache[hook_name][start:end], donor_neg_cache[hook_name][start:end]],
                dim=0,
            ).to(device)

            def _hook(
                act: torch.Tensor,
                hook: Any,
                _donor: torch.Tensor = donor_2b,
                _heads: list[int] = head_list,
            ) -> torch.Tensor:
                out = act.clone()
                if pos_idx is None:
                    out[:, :, _heads, :] = _donor[:, :, _heads, :]
                else:
                    for p in pos_idx:
                        out[:, p, _heads, :] = _donor[:, p, _heads, :]
                return out

            hooks.append((hook_name, _hook))
        return hooks

    return _builder


def _summarize_patch_effect(
    patched_scores: dict[str, np.ndarray],
    clean_scores: dict[str, np.ndarray],
    direction: str,
) -> dict[str, float]:
    """Compute raw and Island-Effect-normalized patch scores for Blocking or Rescuing."""
    ie_wh = float(clean_scores["island_effect"].mean())
    ie_gvo_pos = float((clean_scores["gvo_ni_pos"] - clean_scores["gvo_i_pos"]).mean())
    ie_gvo_wh = float(clean_scores["gvo_island_effect"].mean())
    ie_spill = float(clean_scores["spill_island_effect"].mean())

    if direction == "blocking":
        # Island -> Non-Island: positive means Wh-Licensing dropped toward Island
        d_wh = float(clean_scores["wh_lic_ni"].mean() - patched_scores["wh_lic"].mean())
        d_gvo_pos = float(clean_scores["gvo_ni_pos"].mean() - patched_scores["gvo_pos"].mean())
        d_gvo_wh = float(clean_scores["gvo_wh_lic_ni"].mean() - patched_scores["gvo_wh_lic"].mean())
        d_spill = float(clean_scores["spill_wh_lic_ni"].mean() - patched_scores["spill_wh_lic"].mean())
    elif direction == "rescuing":
        # Non-Island -> Island: positive means Wh-Licensing increased toward Non-Island
        d_wh = float(patched_scores["wh_lic"].mean() - clean_scores["wh_lic_i"].mean())
        d_gvo_pos = float(patched_scores["gvo_pos"].mean() - clean_scores["gvo_i_pos"].mean())
        d_gvo_wh = float(patched_scores["gvo_wh_lic"].mean() - clean_scores["gvo_wh_lic_i"].mean())
        d_spill = float(patched_scores["spill_wh_lic"].mean() - clean_scores["spill_wh_lic_i"].mean())
    else:
        raise ValueError(f"Unknown direction: {direction}")

    safe_div = lambda num, den: float(num / den) if abs(den) > 1e-6 else 0.0
    return {
        "delta_wh_lic": d_wh,
        "norm_wh_lic": safe_div(d_wh, ie_wh),
        "delta_gvo_pos": d_gvo_pos,
        "norm_gvo_pos": safe_div(d_gvo_pos, ie_gvo_pos),
        "delta_gvo_wh_lic": d_gvo_wh,
        "norm_gvo_wh_lic": safe_div(d_gvo_wh, ie_gvo_wh),
        "delta_spill_wh_lic": d_spill,
        "norm_spill_wh_lic": safe_div(d_spill, ie_spill),
    }


def run_stage2a_activation_patching(
    model: TLModel,
    quads: Sequence[AdjunctQuadruple],
    batch_size: int = 32,
    positions: Sequence[str] = tuple(KEY_PATCH_POSITIONS),
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run Stage 2A head-output activation patching (all positions + key positions)."""
    device = model.cfg.device
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    token_bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean_scores = evaluate_clean_quadruples(model, token_bundle, batch_size=batch_size)

    # Subordinator masks (Step 1 core: after/before/while vs extended: because/when/since/once)
    core_mask = np.array([q.adj_sub in STEP1_CORE_SUBORDINATORS for q in quads], dtype=bool)
    other_mask = ~core_mask
    has_both_sub_groups = bool(core_mask.any() and other_mask.any())
    ie_core = float(clean_scores["island_effect"][core_mask].mean()) if core_mask.any() else 1.0
    ie_other = float(clean_scores["island_effect"][other_mask].mean()) if other_mask.any() else 1.0

    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(n_layers)]
    cache_ni_pos = cache_hook_tensors(model, token_bundle["ni_pos"], z_hooks, batch_size=batch_size)
    cache_ni_neg = cache_hook_tensors(model, token_bundle["ni_neg"], z_hooks, batch_size=batch_size)
    cache_i_pos = cache_hook_tensors(model, token_bundle["i_pos"], z_hooks, batch_size=batch_size)
    cache_i_neg = cache_hook_tensors(model, token_bundle["i_neg"], z_hooks, batch_size=batch_size)

    pos_names = list(positions)
    pos_indices = [SLOT_INDICES[p] for p in pos_names]
    n_pos = len(pos_names)

    # Arrays: global [n_layers, n_heads] and position-resolved [n_layers, n_heads, n_pos]
    global_block_wh = np.zeros((n_layers, n_heads), dtype=np.float64)
    global_rescue_wh = np.zeros((n_layers, n_heads), dtype=np.float64)
    global_block_delta = np.zeros((n_layers, n_heads), dtype=np.float64)
    global_rescue_delta = np.zeros((n_layers, n_heads), dtype=np.float64)
    global_block_gvo = np.zeros((n_layers, n_heads), dtype=np.float64)
    global_rescue_gvo = np.zeros((n_layers, n_heads), dtype=np.float64)
    global_comb_core = np.zeros((n_layers, n_heads), dtype=np.float64)
    global_comb_other = np.zeros((n_layers, n_heads), dtype=np.float64)

    pos_block_wh = np.zeros((n_layers, n_heads, n_pos), dtype=np.float64)
    pos_rescue_wh = np.zeros((n_layers, n_heads, n_pos), dtype=np.float64)
    pos_block_gvo = np.zeros((n_layers, n_heads, n_pos), dtype=np.float64)
    pos_rescue_gvo = np.zeros((n_layers, n_heads, n_pos), dtype=np.float64)
    pos_block_spill = np.zeros((n_layers, n_heads, n_pos), dtype=np.float64)
    pos_rescue_spill = np.zeros((n_layers, n_heads, n_pos), dtype=np.float64)

    all_heads = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    iterator = tqdm(all_heads, desc="Stage 2A head patching") if show_progress else all_heads

    for layer, head in iterator:
        # 1. Global (all positions) Blocking & Rescuing
        blk_builder = make_head_z_patch_hooks_builder(
            cache_i_pos, cache_i_neg, [(layer, head)], positions=None, device=device
        )
        blk_raw = eval_paired_patched_run(
            model, token_bundle["ni_pos"], token_bundle["ni_neg"],
            token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
            int(token_bundle["punct_id"]), blk_builder, batch_size=batch_size,
        )
        blk_s = _summarize_patch_effect(blk_raw, clean_scores, direction="blocking")
        global_block_wh[layer, head] = blk_s["norm_wh_lic"]
        global_block_delta[layer, head] = blk_s["delta_wh_lic"]
        global_block_gvo[layer, head] = blk_s["norm_gvo_pos"]

        rsc_builder = make_head_z_patch_hooks_builder(
            cache_ni_pos, cache_ni_neg, [(layer, head)], positions=None, device=device
        )
        rsc_raw = eval_paired_patched_run(
            model, token_bundle["i_pos"], token_bundle["i_neg"],
            token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
            int(token_bundle["punct_id"]), rsc_builder, batch_size=batch_size,
        )
        rsc_s = _summarize_patch_effect(rsc_raw, clean_scores, direction="rescuing")
        global_rescue_wh[layer, head] = rsc_s["norm_wh_lic"]
        global_rescue_delta[layer, head] = rsc_s["delta_wh_lic"]
        global_rescue_gvo[layer, head] = rsc_s["norm_gvo_pos"]

        if has_both_sub_groups:
            blk_c = float((clean_scores["wh_lic_ni"][core_mask] - blk_raw["wh_lic"][core_mask]).mean()) / ie_core
            rsc_c = float((rsc_raw["wh_lic"][core_mask] - clean_scores["wh_lic_i"][core_mask]).mean()) / ie_core
            global_comb_core[layer, head] = 0.5 * (blk_c + rsc_c)
            blk_o = float((clean_scores["wh_lic_ni"][other_mask] - blk_raw["wh_lic"][other_mask]).mean()) / ie_other
            rsc_o = float((rsc_raw["wh_lic"][other_mask] - clean_scores["wh_lic_i"][other_mask]).mean()) / ie_other
            global_comb_other[layer, head] = 0.5 * (blk_o + rsc_o)

        # 2. Position-resolved Blocking & Rescuing
        for pi, pos_idx in enumerate(pos_indices):
            p_blk_builder = make_head_z_patch_hooks_builder(
                cache_i_pos, cache_i_neg, [(layer, head)], positions=[pos_idx], device=device
            )
            p_blk_raw = eval_paired_patched_run(
                model, token_bundle["ni_pos"], token_bundle["ni_neg"],
                token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
                int(token_bundle["punct_id"]), p_blk_builder, batch_size=batch_size,
            )
            p_blk_s = _summarize_patch_effect(p_blk_raw, clean_scores, direction="blocking")
            pos_block_wh[layer, head, pi] = p_blk_s["norm_wh_lic"]
            pos_block_gvo[layer, head, pi] = p_blk_s["norm_gvo_pos"]
            pos_block_spill[layer, head, pi] = p_blk_s["delta_spill_wh_lic"]

            p_rsc_builder = make_head_z_patch_hooks_builder(
                cache_ni_pos, cache_ni_neg, [(layer, head)], positions=[pos_idx], device=device
            )
            p_rsc_raw = eval_paired_patched_run(
                model, token_bundle["i_pos"], token_bundle["i_neg"],
                token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
                int(token_bundle["punct_id"]), p_rsc_builder, batch_size=batch_size,
            )
            p_rsc_s = _summarize_patch_effect(p_rsc_raw, clean_scores, direction="rescuing")
            pos_rescue_wh[layer, head, pi] = p_rsc_s["norm_wh_lic"]
            pos_rescue_gvo[layer, head, pi] = p_rsc_s["norm_gvo_pos"]
            pos_rescue_spill[layer, head, pi] = p_rsc_s["delta_spill_wh_lic"]

    global_combined_wh = 0.5 * (global_block_wh + global_rescue_wh)
    global_combined_gvo = 0.5 * (global_block_gvo + global_rescue_gvo)
    pos_combined_wh = 0.5 * (pos_block_wh + pos_rescue_wh)

    # Build full per-head DataFrame
    rows: list[dict[str, Any]] = []
    for l in range(n_layers):
        for h in range(n_heads):
            row: dict[str, Any] = {
                "layer": l,
                "head": h,
                "head_id": f"L{l}H{h}",
                "block_norm_wh": float(global_block_wh[l, h]),
                "rescue_norm_wh": float(global_rescue_wh[l, h]),
                "combined_norm_wh": float(global_combined_wh[l, h]),
                "block_delta_wh": float(global_block_delta[l, h]),
                "rescue_delta_wh": float(global_rescue_delta[l, h]),
                "block_norm_gvo": float(global_block_gvo[l, h]),
                "rescue_norm_gvo": float(global_rescue_gvo[l, h]),
                "combined_norm_gvo": float(global_combined_gvo[l, h]),
                "combined_norm_wh_step1_core_subs": float(global_comb_core[l, h]),
                "combined_norm_wh_other_subs": float(global_comb_other[l, h]),
            }
            for pi, pname in enumerate(pos_names):
                row[f"block_pos_{pname}"] = float(pos_block_wh[l, h, pi])
                row[f"rescue_pos_{pname}"] = float(pos_rescue_wh[l, h, pi])
                row[f"combined_pos_{pname}"] = float(pos_combined_wh[l, h, pi])
                row[f"block_spill_{pname}"] = float(pos_block_spill[l, h, pi])
                row[f"rescue_spill_{pname}"] = float(pos_rescue_spill[l, h, pi])

            # Role summary scores (pre-gap/boundary region vs gap_verb readout)
            boundary_cols = [
                row[f"combined_pos_{p}"]
                for p in ("main_verb", "obj1", "island_boundary", "subj2")
                if f"combined_pos_{p}" in row
            ]
            row["boundary_region_score"] = float(sum(boundary_cols)) if boundary_cols else 0.0
            row["gap_verb_score"] = float(row.get("combined_pos_gap_verb", 0.0))
            rows.append(row)

    df = pd.DataFrame(rows).sort_values("combined_norm_wh", ascending=False).reset_index(drop=True)

    # Correlations across metrics & directions
    spearman_br = stats.spearmanr(df["block_norm_wh"], df["rescue_norm_wh"])
    pearson_br = stats.pearsonr(df["block_norm_wh"], df["rescue_norm_wh"])
    spearman_wh_gvo = stats.spearmanr(df["combined_norm_wh"], df["combined_norm_gvo"])
    sub_consistency: dict[str, Any] = {}
    if has_both_sub_groups:
        sp_sub = stats.spearmanr(df["combined_norm_wh_step1_core_subs"], df["combined_norm_wh_other_subs"])
        pr_sub = stats.pearsonr(df["combined_norm_wh_step1_core_subs"], df["combined_norm_wh_other_subs"])
        top10_all = set(df.head(10)["head_id"])
        top10_core = set(df.sort_values("combined_norm_wh_step1_core_subs", ascending=False).head(10)["head_id"])
        sub_consistency = {
            "core_subordinators": list(STEP1_CORE_SUBORDINATORS),
            "n_core": int(core_mask.sum()),
            "n_other": int(other_mask.sum()),
            "core_vs_other_spearman_r": float(sp_sub.statistic),
            "core_vs_other_spearman_p": float(sp_sub.pvalue),
            "core_vs_other_pearson_r": float(pr_sub.statistic),
            "core_vs_other_pearson_p": float(pr_sub.pvalue),
            "top10_all_vs_core_overlap": len(top10_all & top10_core),
        }

    # Select early sender heads (layers <= mid_layer) and late receiver heads (layers > mid_layer)
    mid_layer = n_layers // 2
    early_df = df[df["layer"] <= mid_layer].sort_values("boundary_region_score", ascending=False)
    late_df = df[df["layer"] > mid_layer].sort_values("gap_verb_score", ascending=False)

    ranking_json = {
        "schema_version": "1.1",
        "source": "stage2a_activation_patching",
        "model": model.cfg.model_name,
        "n_quadruples": len(quads),
        "baseline": {
            "wh_lic_ni": float(clean_scores["wh_lic_ni"].mean()),
            "wh_lic_i": float(clean_scores["wh_lic_i"].mean()),
            "island_effect": float(clean_scores["island_effect"].mean()),
            "gvo_ni_pos": float(clean_scores["gvo_ni_pos"].mean()),
            "gvo_i_pos": float(clean_scores["gvo_i_pos"].mean()),
            "gvo_island_effect": float(clean_scores["gvo_island_effect"].mean()),
        },
        "correlations": {
            "blocking_vs_rescuing_spearman_r": float(spearman_br.statistic),
            "blocking_vs_rescuing_spearman_p": float(spearman_br.pvalue),
            "blocking_vs_rescuing_pearson_r": float(pearson_br.statistic),
            "blocking_vs_rescuing_pearson_p": float(pearson_br.pvalue),
            "wh_lic_vs_gvo_spearman_r": float(spearman_wh_gvo.statistic),
            "wh_lic_vs_gvo_spearman_p": float(spearman_wh_gvo.pvalue),
        },
        "subordinator_consistency": sub_consistency,
        "ranked_heads": {
            "combined": [[int(r.layer), int(r.head)] for r in df.itertuples()],
            "blocking": [
                [int(r.layer), int(r.head)]
                for r in df.sort_values("block_norm_wh", ascending=False).itertuples()
            ],
            "rescuing": [
                [int(r.layer), int(r.head)]
                for r in df.sort_values("rescue_norm_wh", ascending=False).itertuples()
            ],
            "gvo_combined": [
                [int(r.layer), int(r.head)]
                for r in df.sort_values("combined_norm_gvo", ascending=False).itertuples()
            ],
            "step1_core_subs_combined": [
                [int(r.layer), int(r.head)]
                for r in df.sort_values("combined_norm_wh_step1_core_subs", ascending=False).itertuples()
            ],
            "early_boundary_senders": [
                [int(r.layer), int(r.head)] for r in early_df.head(10).itertuples()
            ],
            "late_gap_receivers": [
                [int(r.layer), int(r.head)] for r in late_df.head(10).itertuples()
            ],
        },
    }

    return {
        "scores_df": df,
        "ranking_json": ranking_json,
        "arrays": {
            "position_names": np.array(pos_names),
            "global_block_wh": global_block_wh,
            "global_rescue_wh": global_rescue_wh,
            "global_combined_wh": global_combined_wh,
            "global_block_gvo": global_block_gvo,
            "global_rescue_gvo": global_rescue_gvo,
            "pos_block_wh": pos_block_wh,
            "pos_rescue_wh": pos_rescue_wh,
            "pos_combined_wh": pos_combined_wh,
            "pos_block_gvo": pos_block_gvo,
            "pos_rescue_gvo": pos_rescue_gvo,
            "pos_block_spill": pos_block_spill,
            "pos_rescue_spill": pos_rescue_spill,
        },
    }
