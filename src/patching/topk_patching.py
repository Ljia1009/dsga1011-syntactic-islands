"""Stage 3.1: Top-k Head-Output Patching on Held-Out Test Split (H_causal vs. H_ling).

Compares top-k heads from H_causal and Step 2B H_ling variants against shared Uniform
Random-k and Layer-Matched Random-k baselines in both Blocking and Rescuing directions,
plus direct per-example paired tests and full Holm-significant H_ling set patching.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np
from tqdm import tqdm

from src.config import DEFAULT_TOP_KS, PRIMARY_K, SEED, SLOT_INDICES
from src.data.quadruples import AdjunctQuadruple, quadruples_to_token_tensors
from src.metrics import bootstrap_ci, paired_ttest_summary
from src.model_utils import TLModel
from src.patching.activation_patching import (
    _summarize_patch_effect,
    cache_hook_tensors,
    eval_paired_patched_run,
    evaluate_clean_quadruples,
    make_head_z_patch_hooks_builder,
)


def sample_random_heads(
    k: int,
    rng: np.random.Generator,
    n_layers: int = 12,
    n_heads: int = 12,
) -> list[tuple[int, int]]:
    """Sample k distinct (layer, head) pairs uniformly without replacement."""
    flat = rng.choice(n_layers * n_heads, size=k, replace=False)
    return [(int(idx // n_heads), int(idx % n_heads)) for idx in flat]


def sample_layer_matched_random_heads(
    target_heads: Sequence[tuple[int, int]],
    rng: np.random.Generator,
    n_heads: int = 12,
) -> list[tuple[int, int]]:
    """Sample distinct heads preserving the exact per-layer count of `target_heads`."""
    layer_counts = Counter(int(l) for l, _ in target_heads)
    sampled: list[tuple[int, int]] = []
    for layer, count in sorted(layer_counts.items()):
        chosen = rng.choice(n_heads, size=count, replace=False)
        for h in chosen:
            sampled.append((layer, int(h)))
    return sampled


def _empirical_p_greater_equal(observed: float, null_samples: Sequence[float]) -> float:
    arr = np.asarray(null_samples, dtype=np.float64)
    return float((np.sum(arr >= observed) + 1) / (len(arr) + 1))


def _z_score(observed: float, null_samples: Sequence[float]) -> float:
    arr = np.asarray(null_samples, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    if std < 1e-8:
        return 0.0
    return float((observed - arr.mean()) / std)


def _ctrl_stats(obs_val: float, samples: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "z_score": _z_score(obs_val, arr),
        "p_value": _empirical_p_greater_equal(obs_val, arr),
    }


def _build_eval_fn(
    model: TLModel,
    token_bundle: dict[str, Any],
    clean_scores: dict[str, np.ndarray],
    cache_ni_pos: dict[str, Any],
    cache_ni_neg: dict[str, Any],
    cache_i_pos: dict[str, Any],
    cache_i_neg: dict[str, Any],
    batch_size: int,
):
    device = model.cfg.device
    ie_wh = float(clean_scores["island_effect"].mean())

    def _eval_set(
        heads: Sequence[tuple[int, int]],
        positions: Sequence[int] | None,
        return_per_example: bool = False,
    ) -> dict[str, Any]:
        blk_builder = make_head_z_patch_hooks_builder(
            cache_i_pos, cache_i_neg, heads, positions=positions, device=device
        )
        blk_raw = eval_paired_patched_run(
            model, token_bundle["ni_pos"], token_bundle["ni_neg"],
            token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
            int(token_bundle["punct_id"]), blk_builder, batch_size=batch_size,
        )
        rsc_builder = make_head_z_patch_hooks_builder(
            cache_ni_pos, cache_ni_neg, heads, positions=positions, device=device
        )
        rsc_raw = eval_paired_patched_run(
            model, token_bundle["i_pos"], token_bundle["i_neg"],
            token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
            int(token_bundle["punct_id"]), rsc_builder, batch_size=batch_size,
        )
        out: dict[str, Any] = {
            "blocking": _summarize_patch_effect(blk_raw, clean_scores, direction="blocking"),
            "rescuing": _summarize_patch_effect(rsc_raw, clean_scores, direction="rescuing"),
        }
        if return_per_example:
            out["per_example_blocking_delta_wh"] = clean_scores["wh_lic_ni"] - blk_raw["wh_lic"]
            out["per_example_rescuing_delta_wh"] = rsc_raw["wh_lic"] - clean_scores["wh_lic_i"]
            out["ie_wh"] = ie_wh
        return out

    return _eval_set


def run_stage3_1_topk_patching(
    model: TLModel,
    quads: Sequence[AdjunctQuadruple],
    ranked_heads: Sequence[tuple[int, int]],
    head_set_name: str = "H_causal",
    ks: Sequence[int] = DEFAULT_TOP_KS,
    n_random_trials: int = 30,
    batch_size: int = 32,
    seed: int = SEED,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run Top-k head-output patching for a single ranked head set in both directions."""
    device = model.cfg.device
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    rng = np.random.default_rng(seed)
    token_bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean_scores = evaluate_clean_quadruples(model, token_bundle, batch_size=batch_size)

    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(n_layers)]
    cache_ni_pos = cache_hook_tensors(model, token_bundle["ni_pos"], z_hooks, batch_size=batch_size)
    cache_ni_neg = cache_hook_tensors(model, token_bundle["ni_neg"], z_hooks, batch_size=batch_size)
    cache_i_pos = cache_hook_tensors(model, token_bundle["i_pos"], z_hooks, batch_size=batch_size)
    cache_i_neg = cache_hook_tensors(model, token_bundle["i_neg"], z_hooks, batch_size=batch_size)

    eval_set = _build_eval_fn(
        model, token_bundle, clean_scores,
        cache_ni_pos, cache_ni_neg, cache_i_pos, cache_i_neg, batch_size,
    )

    position_modes: dict[str, list[int] | None] = {
        "all_positions": None,
        "key_positions": [SLOT_INDICES["island_boundary"], SLOT_INDICES["gap_verb"]],
    }

    results_by_mode: dict[str, list[dict[str, Any]]] = {}
    for mode_name, pos_list in position_modes.items():
        mode_records: list[dict[str, Any]] = []
        k_iter = tqdm(ks, desc=f"Stage 3.1 ({head_set_name} | {mode_name})") if show_progress else ks
        for k in k_iter:
            top_heads = [(int(l), int(h)) for l, h in ranked_heads[:k]]
            obs = eval_set(top_heads, pos_list)

            rand_blk_wh, rand_rsc_wh, rand_blk_gvo, rand_rsc_gvo = [], [], [], []
            lm_blk_wh, lm_rsc_wh, lm_blk_gvo, lm_rsc_gvo = [], [], [], []
            for _ in range(n_random_trials):
                r_heads = sample_random_heads(k, rng, n_layers=n_layers, n_heads=n_heads)
                r_res = eval_set(r_heads, pos_list)
                rand_blk_wh.append(r_res["blocking"]["norm_wh_lic"])
                rand_rsc_wh.append(r_res["rescuing"]["norm_wh_lic"])
                rand_blk_gvo.append(r_res["blocking"]["norm_gvo_pos"])
                rand_rsc_gvo.append(r_res["rescuing"]["norm_gvo_pos"])

                lm_heads = sample_layer_matched_random_heads(top_heads, rng, n_heads=n_heads)
                lm_res = eval_set(lm_heads, pos_list)
                lm_blk_wh.append(lm_res["blocking"]["norm_wh_lic"])
                lm_rsc_wh.append(lm_res["rescuing"]["norm_wh_lic"])
                lm_blk_gvo.append(lm_res["blocking"]["norm_gvo_pos"])
                lm_rsc_gvo.append(lm_res["rescuing"]["norm_gvo_pos"])

            mode_records.append({
                "k": int(k),
                "heads": [[l, h] for l, h in top_heads],
                "target": obs,
                "random_control": {
                    "blocking_norm_wh": _ctrl_stats(obs["blocking"]["norm_wh_lic"], rand_blk_wh),
                    "rescuing_norm_wh": _ctrl_stats(obs["rescuing"]["norm_wh_lic"], rand_rsc_wh),
                    "blocking_norm_gvo": _ctrl_stats(obs["blocking"]["norm_gvo_pos"], rand_blk_gvo),
                    "rescuing_norm_gvo": _ctrl_stats(obs["rescuing"]["norm_gvo_pos"], rand_rsc_gvo),
                },
                "layer_matched_control": {
                    "blocking_norm_wh": _ctrl_stats(obs["blocking"]["norm_wh_lic"], lm_blk_wh),
                    "rescuing_norm_wh": _ctrl_stats(obs["rescuing"]["norm_wh_lic"], lm_rsc_wh),
                    "blocking_norm_gvo": _ctrl_stats(obs["blocking"]["norm_gvo_pos"], lm_blk_gvo),
                    "rescuing_norm_gvo": _ctrl_stats(obs["rescuing"]["norm_gvo_pos"], lm_rsc_gvo),
                },
            })
        results_by_mode[mode_name] = mode_records

    return {
        "head_set_name": head_set_name,
        "n_quadruples": len(quads),
        "n_random_trials": int(n_random_trials),
        "seed": int(seed),
        "baseline": {
            "wh_lic_ni": float(clean_scores["wh_lic_ni"].mean()),
            "wh_lic_i": float(clean_scores["wh_lic_i"].mean()),
            "island_effect": float(clean_scores["island_effect"].mean()),
            "gvo_ni_pos": float(clean_scores["gvo_ni_pos"].mean()),
            "gvo_i_pos": float(clean_scores["gvo_i_pos"].mean()),
            "gvo_island_effect": float(clean_scores["gvo_island_effect"].mean()),
        },
        "modes": results_by_mode,
    }


def run_stage3_1_head_to_head(
    model: TLModel,
    quads: Sequence[AdjunctQuadruple],
    head_rankings: dict[str, Sequence[tuple[int, int]]],
    full_significant_sets: dict[str, Sequence[tuple[int, int]]] | None = None,
    layer_matched_all_k_sets: Sequence[str] = ("H_causal", "H_ling_fa_t"),
    ks: Sequence[int] = DEFAULT_TOP_KS,
    primary_k: int = PRIMARY_K,
    n_random_trials: int = 30,
    batch_size: int = 32,
    seed: int = SEED,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run unified head-to-head Top-k patching comparing H_causal vs. Step 2B H_ling rankings.

    Caches hook_z once on the held-out Test split, evaluates shared Uniform Random-k controls,
    per-set Layer-Matched Random-k controls (all k for primary sets, k=primary_k for all sets),
    per-example paired tests comparing H_causal vs each H_ling set at k=primary_k, and optional
    full Holm-significant H_ling set patching vs size-matched random controls.
    """
    device = model.cfg.device
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    rng = np.random.default_rng(seed)
    token_bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean_scores = evaluate_clean_quadruples(model, token_bundle, batch_size=batch_size)
    ie_wh = float(clean_scores["island_effect"].mean())

    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(n_layers)]
    cache_ni_pos = cache_hook_tensors(model, token_bundle["ni_pos"], z_hooks, batch_size=batch_size)
    cache_ni_neg = cache_hook_tensors(model, token_bundle["ni_neg"], z_hooks, batch_size=batch_size)
    cache_i_pos = cache_hook_tensors(model, token_bundle["i_pos"], z_hooks, batch_size=batch_size)
    cache_i_neg = cache_hook_tensors(model, token_bundle["i_neg"], z_hooks, batch_size=batch_size)

    eval_set = _build_eval_fn(
        model, token_bundle, clean_scores,
        cache_ni_pos, cache_ni_neg, cache_i_pos, cache_i_neg, batch_size,
    )

    position_modes: dict[str, list[int] | None] = {
        "all_positions": None,
        "key_positions": [SLOT_INDICES["island_boundary"], SLOT_INDICES["gap_verb"]],
    }

    # Pre-sample shared uniform random draws per k
    shared_rand_draws = {
        k: [sample_random_heads(k, rng, n_layers=n_layers, n_heads=n_heads) for _ in range(n_random_trials)]
        for k in ks
    }

    baseline_summary = {
        "wh_lic_ni": float(clean_scores["wh_lic_ni"].mean()),
        "wh_lic_i": float(clean_scores["wh_lic_i"].mean()),
        "island_effect": ie_wh,
        "gvo_ni_pos": float(clean_scores["gvo_ni_pos"].mean()),
        "gvo_i_pos": float(clean_scores["gvo_i_pos"].mean()),
        "gvo_island_effect": float(clean_scores["gvo_island_effect"].mean()),
    }

    # Evaluate shared uniform random controls once per (mode, k)
    shared_rand_samples: dict[str, dict[int, dict[str, list[float]]]] = {}
    for mode_name, pos_list in position_modes.items():
        shared_rand_samples[mode_name] = {}
        k_iter = tqdm(ks, desc=f"Stage 3.1 shared random ({mode_name})") if show_progress else ks
        for k in k_iter:
            b_wh, r_wh, b_gvo, r_gvo = [], [], [], []
            for r_heads in shared_rand_draws[k]:
                r_res = eval_set(r_heads, pos_list)
                b_wh.append(r_res["blocking"]["norm_wh_lic"])
                r_wh.append(r_res["rescuing"]["norm_wh_lic"])
                b_gvo.append(r_res["blocking"]["norm_gvo_pos"])
                r_gvo.append(r_res["rescuing"]["norm_gvo_pos"])
            shared_rand_samples[mode_name][k] = {
                "blocking_norm_wh": b_wh,
                "rescuing_norm_wh": r_wh,
                "blocking_norm_gvo": b_gvo,
                "rescuing_norm_gvo": r_gvo,
            }

    # Evaluate every ranked head set across ks & modes
    per_set_results: dict[str, dict[str, Any]] = {}
    per_example_k10: dict[str, dict[str, dict[str, np.ndarray]]] = {m: {} for m in position_modes}

    for set_name, ranked in head_rankings.items():
        modes_out: dict[str, list[dict[str, Any]]] = {}
        for mode_name, pos_list in position_modes.items():
            records: list[dict[str, Any]] = []
            k_iter = tqdm(ks, desc=f"Stage 3.1 {set_name} ({mode_name})") if show_progress else ks
            for k in k_iter:
                top_heads = [(int(l), int(h)) for l, h in ranked[:k]]
                want_pe = (k == primary_k)
                obs_full = eval_set(top_heads, pos_list, return_per_example=want_pe)
                obs = {"blocking": obs_full["blocking"], "rescuing": obs_full["rescuing"]}
                if want_pe:
                    per_example_k10[mode_name][set_name] = {
                        "blocking": obs_full["per_example_blocking_delta_wh"],
                        "rescuing": obs_full["per_example_rescuing_delta_wh"],
                    }

                rs = shared_rand_samples[mode_name][k]
                rec: dict[str, Any] = {
                    "k": int(k),
                    "heads": [[l, h] for l, h in top_heads],
                    "target": obs,
                    "random_control": {
                        "blocking_norm_wh": _ctrl_stats(obs["blocking"]["norm_wh_lic"], rs["blocking_norm_wh"]),
                        "rescuing_norm_wh": _ctrl_stats(obs["rescuing"]["norm_wh_lic"], rs["rescuing_norm_wh"]),
                        "blocking_norm_gvo": _ctrl_stats(obs["blocking"]["norm_gvo_pos"], rs["blocking_norm_gvo"]),
                        "rescuing_norm_gvo": _ctrl_stats(obs["rescuing"]["norm_gvo_pos"], rs["rescuing_norm_gvo"]),
                    },
                }

                # Layer-matched random control (all k for primary sets, k=primary_k for all sets)
                if set_name in layer_matched_all_k_sets or k == primary_k:
                    lm_b_wh, lm_r_wh, lm_b_gvo, lm_r_gvo = [], [], [], []
                    for _ in range(n_random_trials):
                        lm_heads = sample_layer_matched_random_heads(top_heads, rng, n_heads=n_heads)
                        lm_res = eval_set(lm_heads, pos_list)
                        lm_b_wh.append(lm_res["blocking"]["norm_wh_lic"])
                        lm_r_wh.append(lm_res["rescuing"]["norm_wh_lic"])
                        lm_b_gvo.append(lm_res["blocking"]["norm_gvo_pos"])
                        lm_r_gvo.append(lm_res["rescuing"]["norm_gvo_pos"])
                    rec["layer_matched_control"] = {
                        "blocking_norm_wh": _ctrl_stats(obs["blocking"]["norm_wh_lic"], lm_b_wh),
                        "rescuing_norm_wh": _ctrl_stats(obs["rescuing"]["norm_wh_lic"], lm_r_wh),
                        "blocking_norm_gvo": _ctrl_stats(obs["blocking"]["norm_gvo_pos"], lm_b_gvo),
                        "rescuing_norm_gvo": _ctrl_stats(obs["rescuing"]["norm_gvo_pos"], lm_r_gvo),
                    }
                records.append(rec)
            modes_out[mode_name] = records

        per_set_results[set_name] = {
            "head_set_name": set_name,
            "n_quadruples": len(quads),
            "n_random_trials": int(n_random_trials),
            "seed": int(seed),
            "baseline": baseline_summary,
            "modes": modes_out,
        }

    # Direct per-example paired tests at k = primary_k: H_causal vs every other set
    paired_vs_h_causal: dict[str, dict[str, Any]] = {}
    if "H_causal" in head_rankings:
        for mode_name in position_modes:
            paired_vs_h_causal[mode_name] = {}
            hc_pe = per_example_k10[mode_name]["H_causal"]
            for set_name in head_rankings:
                if set_name == "H_causal":
                    continue
                other_pe = per_example_k10[mode_name][set_name]
                paired_vs_h_causal[mode_name][set_name] = {}
                for direction in ("blocking", "rescuing"):
                    diff_raw = hc_pe[direction] - other_pe[direction]
                    diff_norm = diff_raw / ie_wh if abs(ie_wh) > 1e-6 else diff_raw
                    paired_vs_h_causal[mode_name][set_name][direction] = {
                        "diff_norm_wh": bootstrap_ci(diff_norm, seed=seed),
                        "ttest": paired_ttest_summary(diff_norm),
                    }

    # Optional: patch full Holm-significant H_ling sets vs size-matched random controls
    full_set_results: dict[str, dict[str, Any]] = {}
    if full_significant_sets:
        for fs_name, fs_heads_raw in full_significant_sets.items():
            fs_heads = [(int(l), int(h)) for l, h in fs_heads_raw]
            k_fs = len(fs_heads)
            if k_fs == 0:
                continue
            full_set_results[fs_name] = {"n_heads": k_fs, "heads": [[l, h] for l, h in fs_heads], "modes": {}}
            for mode_name, pos_list in position_modes.items():
                obs = eval_set(fs_heads, pos_list)
                r_b_wh, r_r_wh, lm_b_wh, lm_r_wh = [], [], [], []
                for _ in range(n_random_trials):
                    r_res = eval_set(sample_random_heads(k_fs, rng, n_layers=n_layers, n_heads=n_heads), pos_list)
                    r_b_wh.append(r_res["blocking"]["norm_wh_lic"])
                    r_r_wh.append(r_res["rescuing"]["norm_wh_lic"])
                    lm_res = eval_set(sample_layer_matched_random_heads(fs_heads, rng, n_heads=n_heads), pos_list)
                    lm_b_wh.append(lm_res["blocking"]["norm_wh_lic"])
                    lm_r_wh.append(lm_res["rescuing"]["norm_wh_lic"])
                full_set_results[fs_name]["modes"][mode_name] = {
                    "target": obs,
                    "random_control": {
                        "blocking_norm_wh": _ctrl_stats(obs["blocking"]["norm_wh_lic"], r_b_wh),
                        "rescuing_norm_wh": _ctrl_stats(obs["rescuing"]["norm_wh_lic"], r_r_wh),
                    },
                    "layer_matched_control": {
                        "blocking_norm_wh": _ctrl_stats(obs["blocking"]["norm_wh_lic"], lm_b_wh),
                        "rescuing_norm_wh": _ctrl_stats(obs["rescuing"]["norm_wh_lic"], lm_r_wh),
                    },
                }

    return {
        "primary_k": int(primary_k),
        "n_quadruples": len(quads),
        "n_random_trials": int(n_random_trials),
        "seed": int(seed),
        "baseline": baseline_summary,
        "head_sets": per_set_results,
        "paired_tests_vs_h_causal_k10": paired_vs_h_causal,
        "full_significant_sets": full_set_results,
    }
