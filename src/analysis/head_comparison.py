"""Stage 2 Comparison: H_causal (Stage 2A) vs. H_ling (Step 2B & Matched-Quadruple Declaratives)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DECL_FINAL_SLOT_INDICES, DECL_SLOT_INDICES
from src.data.quadruples import AdjunctQuadruple, quadruples_to_declarative_tensors
from src.model_utils import TLModel
from src.patching.activation_patching import cache_hook_tensors


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return out


def _paired_head_stats(attn_ni: np.ndarray, attn_i: np.ndarray) -> dict[str, np.ndarray]:
    """Paired one-sided t-tests per head (attn_ni, attn_i of shape [N, n_layers, n_heads])."""
    d = (attn_ni - attn_i).astype(np.float64)
    n = d.shape[0]
    mean_d = d.mean(axis=0)
    sd_d = d.std(axis=0, ddof=1)
    se_d = sd_d / np.sqrt(n)
    const = se_d <= 1e-15
    t_stat = np.divide(mean_d, se_d, out=np.zeros_like(mean_d), where=~const)
    dz = np.divide(mean_d, sd_d, out=np.zeros_like(mean_d), where=~const)
    p_g = np.where(const, 1.0, stats.t.sf(t_stat, n - 1))
    p_b = np.where(const, 1.0, stats.t.cdf(t_stat, n - 1))
    p_holm_g = _holm_adjust(p_g.ravel()).reshape(p_g.shape)
    p_holm_b = _holm_adjust(p_b.ravel()).reshape(p_b.shape)
    return {
        "mean_ni": attn_ni.mean(axis=0),
        "mean_i": attn_i.mean(axis=0),
        "mean_diff": mean_d,
        "t_stat": t_stat,
        "cohens_dz": dz,
        "p_raw_good_gt_bad": p_g,
        "p_holm_good_gt_bad": p_holm_g,
        "sig_good_gt_bad": (p_holm_g <= 0.05) & (mean_d > 0),
        "p_raw_bad_gt_good": p_b,
        "p_holm_bad_gt_good": p_holm_b,
        "sig_bad_gt_good": (p_holm_b <= 0.05) & (mean_d < 0),
    }


def profile_quadruple_declarative_attention(
    model: TLModel,
    quads: Sequence[AdjunctQuadruple],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Measure incoming attention in matched declaratives derived from our Stage 1 quadruples.

    Measures three complementary incoming-attention metrics:
      1. `quad_final`: "." (pos 8) -> "Bob" (pos 7) in period-adjacent declaratives
         (mirrors Step 2B's exact query-key geometry).
      2. `quad_late_target`: average over {"post_gap" (8), "." (9)} -> "Bob" (7)
         (mirrors Proposal lines 24-25).
      3. `quad_late_clause`: average over {"post_gap" (8), "." (9)} -> embedded clause
         summed over {subj2 (5), gap_verb (6), "Bob" (7)} (mirrors Proposal lines 24-25).
    """
    device = model.cfg.device
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    tensors = quadruples_to_declarative_tensors(quads, model.tokenizer, device=device)
    pattern_hooks = [f"blocks.{l}.attn.hook_pattern" for l in range(n_layers)]

    c_ni = cache_hook_tensors(model, tensors["decl_ni"], pattern_hooks, batch_size=batch_size)
    c_i = cache_hook_tensors(model, tensors["decl_i"], pattern_hooks, batch_size=batch_size)
    cf_ni = cache_hook_tensors(model, tensors["decl_final_ni"], pattern_hooks, batch_size=batch_size)
    cf_i = cache_hook_tensors(model, tensors["decl_final_i"], pattern_hooks, batch_size=batch_size)

    n = len(quads)
    arr_final_ni = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    arr_final_i = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    arr_lt_ni = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    arr_lt_i = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    arr_lc_ni = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    arr_lc_i = np.zeros((n, n_layers, n_heads), dtype=np.float64)

    q_final = DECL_FINAL_SLOT_INDICES["punct"]
    k_final = DECL_FINAL_SLOT_INDICES["target"]

    q_late = [DECL_SLOT_INDICES["post_gap"], DECL_SLOT_INDICES["punct"]]
    k_target = DECL_SLOT_INDICES["target"]
    k_clause = [DECL_SLOT_INDICES["subj2"], DECL_SLOT_INDICES["gap_verb"], DECL_SLOT_INDICES["target"]]

    for l in range(n_layers):
        hname = f"blocks.{l}.attn.hook_pattern"
        # shape: [N, n_heads, seq, seq]
        pf_ni = cf_ni[hname].numpy()
        pf_i = cf_i[hname].numpy()
        arr_final_ni[:, l, :] = pf_ni[:, :, q_final, k_final]
        arr_final_i[:, l, :] = pf_i[:, :, q_final, k_final]

        p_ni = c_ni[hname].numpy()
        p_i = c_i[hname].numpy()
        arr_lt_ni[:, l, :] = p_ni[:, :, q_late, k_target].mean(axis=2)
        arr_lt_i[:, l, :] = p_i[:, :, q_late, k_target].mean(axis=2)

        # Sum attention over embedded clause keys, then average across the two late queries
        arr_lc_ni[:, l, :] = p_ni[:, :, q_late, :][:, :, :, k_clause].sum(axis=3).mean(axis=2)
        arr_lc_i[:, l, :] = p_i[:, :, q_late, :][:, :, :, k_clause].sum(axis=3).mean(axis=2)

    s_final = _paired_head_stats(arr_final_ni, arr_final_i)
    s_lt = _paired_head_stats(arr_lt_ni, arr_lt_i)
    s_lc = _paired_head_stats(arr_lc_ni, arr_lc_i)

    # Global (all-head average) paired tests
    def _global_test(a_ni: np.ndarray, a_i: np.ndarray) -> dict[str, float]:
        g_ni = a_ni.mean(axis=(1, 2))
        g_i = a_i.mean(axis=(1, 2))
        diff = g_ni - g_i
        t_val, p_two = stats.ttest_1samp(diff, 0.0)
        p_one = float(stats.t.sf(t_val, len(diff) - 1))
        return {
            "n": int(len(diff)),
            "mean_ni": float(g_ni.mean()),
            "mean_i": float(g_i.mean()),
            "mean_diff": float(diff.mean()),
            "cohens_dz": float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0,
            "t_stat": float(t_val),
            "p_one_sided_good_gt_bad": p_one,
            "p_two_sided": float(p_two),
            "frac_positive": float((diff > 0).mean()),
        }

    rows: list[dict[str, Any]] = []
    for l in range(n_layers):
        for h in range(n_heads):
            rows.append({
                "layer": l,
                "head": h,
                "quad_final_mean_diff": float(s_final["mean_diff"][l, h]),
                "quad_final_t": float(s_final["t_stat"][l, h]),
                "quad_final_dz": float(s_final["cohens_dz"][l, h]),
                "quad_final_sig_good_gt_bad": bool(s_final["sig_good_gt_bad"][l, h]),
                "quad_final_sig_bad_gt_good": bool(s_final["sig_bad_gt_good"][l, h]),
                "quad_late_target_mean_diff": float(s_lt["mean_diff"][l, h]),
                "quad_late_target_t": float(s_lt["t_stat"][l, h]),
                "quad_late_target_dz": float(s_lt["cohens_dz"][l, h]),
                "quad_late_target_sig_good_gt_bad": bool(s_lt["sig_good_gt_bad"][l, h]),
                "quad_late_clause_mean_diff": float(s_lc["mean_diff"][l, h]),
                "quad_late_clause_t": float(s_lc["t_stat"][l, h]),
                "quad_late_clause_dz": float(s_lc["cohens_dz"][l, h]),
                "quad_late_clause_sig_good_gt_bad": bool(s_lc["sig_good_gt_bad"][l, h]),
            })

    df = pd.DataFrame(rows).sort_values(["layer", "head"]).reset_index(drop=True)
    return {
        "n_quadruples": n,
        "global_tests": {
            "quad_final": _global_test(arr_final_ni, arr_final_i),
            "quad_late_target": _global_test(arr_lt_ni, arr_lt_i),
            "quad_late_clause": _global_test(arr_lc_ni, arr_lc_i),
        },
        "significant_counts": {
            "quad_final_good_gt_bad": int(df["quad_final_sig_good_gt_bad"].sum()),
            "quad_final_bad_gt_good": int(df["quad_final_sig_bad_gt_good"].sum()),
            "quad_late_target_good_gt_bad": int(df["quad_late_target_sig_good_gt_bad"].sum()),
            "quad_late_clause_good_gt_bad": int(df["quad_late_clause_sig_good_gt_bad"].sum()),
        },
        "df": df,
    }


def hypergeom_overlap_stats(
    set_a: set[tuple[int, int]],
    set_b: set[tuple[int, int]],
    total_heads: int = 144,
) -> dict[str, Any]:
    """Compute intersection, Jaccard, expected overlap, fold enrichment, and exact hypergeometric p-value."""
    inter = sorted(set_a & set_b)
    union = set_a | set_b
    k_a = len(set_a)
    k_b = len(set_b)
    x = len(inter)
    expected = (k_a * k_b) / float(total_heads) if total_heads > 0 else 0.0
    p_enrich = float(stats.hypergeom.sf(x - 1, total_heads, k_a, k_b)) if x > 0 else 1.0
    p_deplete = float(stats.hypergeom.cdf(x, total_heads, k_a, k_b))
    jaccard = float(x / len(union)) if union else 0.0
    fold = float(x / expected) if expected > 0 else 0.0
    return {
        "size_a": k_a,
        "size_b": k_b,
        "overlap": x,
        "expected": float(expected),
        "fold_enrichment": fold,
        "jaccard": jaccard,
        "p_enrichment": p_enrich,
        "p_depletion": p_deplete,
        "shared_heads": [f"L{l}H{h}" for l, h in inter],
    }


def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    sp = stats.spearmanr(x, y)
    pr = stats.pearsonr(x, y)
    return {
        "spearman_r": float(sp.statistic),
        "spearman_p": float(sp.pvalue),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
    }


def compare_h_causal_and_h_ling(
    h_causal_df: pd.DataFrame,
    h_ling_df: pd.DataFrame,
    quad_decl_df: pd.DataFrame | None = None,
    overlap_ks: Sequence[int] = (5, 10, 15, 20),
) -> dict[str, Any]:
    """Run comprehensive statistical comparison between H_causal and Step 2B / Quadruple H_ling."""
    merged = h_causal_df.merge(
        h_ling_df.drop(columns=["head_id"], errors="ignore"),
        on=["layer", "head"],
        validate="one_to_one",
    )
    if quad_decl_df is not None:
        merged = merged.merge(quad_decl_df, on=["layer", "head"], validate="one_to_one")

    merged = merged.sort_values("combined_norm_wh", ascending=False).reset_index(drop=True)
    total_heads = len(merged)

    # 1. Rank & linear correlations
    hc_cols = [
        "combined_norm_wh",
        "block_norm_wh",
        "rescue_norm_wh",
        "combined_norm_gvo",
        "boundary_region_score",
        "gap_verb_score",
    ]
    hl_cols = [
        "fa_t",
        "fa_mean_diff",
        "fa_abs_t",
        "fa_ext_t",
        "cnp_t",
        "cnp_mean_diff",
        "wh_t",
        "wh_mean_diff",
        "mean_dz_fa_cnp",
        "mean_dz_all3",
    ]
    if quad_decl_df is not None:
        hl_cols.extend([
            "quad_final_t",
            "quad_final_mean_diff",
            "quad_late_target_t",
            "quad_late_clause_t",
        ])

    correlations: dict[str, dict[str, dict[str, float]]] = {}
    for hc_c in hc_cols:
        correlations[hc_c] = {}
        x = merged[hc_c].to_numpy(dtype=np.float64)
        for hl_c in hl_cols:
            y = merged[hl_c].to_numpy(dtype=np.float64)
            correlations[hc_c][hl_c] = _corr_pair(x, y)

    # Cross-validation: Step 2B finite_adjunct_balanced vs our matched-quadruple declaratives
    decl_cross_validation: dict[str, dict[str, float]] = {}
    if quad_decl_df is not None:
        for pair_name, c1, c2 in [
            ("fa_t_vs_quad_final_t", "fa_t", "quad_final_t"),
            ("fa_diff_vs_quad_final_diff", "fa_mean_diff", "quad_final_mean_diff"),
            ("fa_t_vs_quad_late_target_t", "fa_t", "quad_late_target_t"),
            ("fa_t_vs_quad_late_clause_t", "fa_t", "quad_late_clause_t"),
            ("cnp_t_vs_quad_final_t", "cnp_t", "quad_final_t"),
            ("wh_t_vs_quad_final_t", "wh_t", "quad_final_t"),
            ("fa_t_vs_cnp_t", "fa_t", "cnp_t"),
            ("fa_t_vs_wh_t", "fa_t", "wh_t"),
            ("cnp_t_vs_wh_t", "cnp_t", "wh_t"),
        ]:
            decl_cross_validation[pair_name] = _corr_pair(
                merged[c1].to_numpy(dtype=np.float64),
                merged[c2].to_numpy(dtype=np.float64),
            )

    # 2. Top-k overlaps (H_causal combined vs every H_ling ranking)
    hc_order = [(int(r.layer), int(r.head)) for r in merged.itertuples()]

    def _rank_by(cols: list[str], ascending: list[bool]) -> list[tuple[int, int]]:
        sub = merged.sort_values(cols + ["layer", "head"], ascending=ascending + [True, True])
        return [(int(r.layer), int(r.head)) for r in sub.itertuples()]

    ranking_orders: dict[str, list[tuple[int, int]]] = {
        "fa_t": _rank_by(["fa_t"], [False]),
        "fa_diff": _rank_by(["fa_mean_diff"], [False]),
        "fa_bad_gt_good_t": _rank_by(["fa_t"], [True]),
        "fa_abs_t": _rank_by(["fa_abs_t"], [False]),
        "cnp_t": _rank_by(["cnp_t"], [False]),
        "cnp_diff": _rank_by(["cnp_mean_diff"], [False]),
        "wh_t": _rank_by(["wh_t"], [False]),
        "wh_diff": _rank_by(["wh_mean_diff"], [False]),
        "shared_fa_cnp_t": _rank_by(["sig_fa_and_cnp", "mean_dz_fa_cnp"], [False, False]),
        "shared_all3_t": _rank_by(
            ["sig_all3", "n_islands_sig_good_gt_bad", "mean_dz_all3"], [False, False, False]
        ),
    }
    if quad_decl_df is not None:
        ranking_orders["quad_final_t"] = _rank_by(["quad_final_t"], [False])
        ranking_orders["quad_late_target_t"] = _rank_by(["quad_late_target_t"], [False])
        ranking_orders["quad_late_clause_t"] = _rank_by(["quad_late_clause_t"], [False])

    topk_overlaps: dict[str, dict[str, dict[str, Any]]] = {}
    for name, order in ranking_orders.items():
        topk_overlaps[name] = {}
        for k in overlap_ks:
            topk_overlaps[name][f"k={k}"] = hypergeom_overlap_stats(
                set(hc_order[:k]), set(order[:k]), total_heads=total_heads
            )

    # 3. Enrichment of Top-10 and Top-20 H_causal inside Step 2B Holm-significant head sets
    sig_sets: dict[str, set[tuple[int, int]]] = {
        "fa_good_gt_bad": {(int(r.layer), int(r.head)) for r in merged[merged["fa_sig_good_gt_bad"]].itertuples()},
        "fa_bad_gt_good": {(int(r.layer), int(r.head)) for r in merged[merged["fa_sig_bad_gt_good"]].itertuples()},
        "cnp_good_gt_bad": {(int(r.layer), int(r.head)) for r in merged[merged["cnp_sig_good_gt_bad"]].itertuples()},
        "wh_good_gt_bad": {(int(r.layer), int(r.head)) for r in merged[merged["wh_sig_good_gt_bad"]].itertuples()},
        "shared_fa_cnp": {(int(r.layer), int(r.head)) for r in merged[merged["sig_fa_and_cnp"]].itertuples()},
        "shared_all3": {(int(r.layer), int(r.head)) for r in merged[merged["sig_all3"]].itertuples()},
    }
    if quad_decl_df is not None:
        sig_sets["quad_final_good_gt_bad"] = {
            (int(r.layer), int(r.head)) for r in merged[merged["quad_final_sig_good_gt_bad"]].itertuples()
        }
        sig_sets["quad_late_target_good_gt_bad"] = {
            (int(r.layer), int(r.head))
            for r in merged[merged["quad_late_target_sig_good_gt_bad"]].itertuples()
        }

    sig_enrichment: dict[str, dict[str, dict[str, Any]]] = {}
    for k in (10, 20):
        hc_top = set(hc_order[:k])
        sig_enrichment[f"top{k}_h_causal"] = {
            sname: hypergeom_overlap_stats(hc_top, sset, total_heads=total_heads)
            for sname, sset in sig_sets.items()
        }

    # 4. Layer distribution summaries
    n_layers = int(merged["layer"].max()) + 1

    def _layer_summary(heads: Sequence[tuple[int, int]]) -> dict[str, Any]:
        layers = [l for l, _ in heads]
        counts = [layers.count(l) for l in range(n_layers)]
        return {
            "count": len(heads),
            "mean_layer": float(np.mean(layers)) if layers else 0.0,
            "std_layer": float(np.std(layers, ddof=1)) if len(layers) > 1 else 0.0,
            "per_layer": counts,
        }

    layer_profiles = {
        "h_causal_top10": _layer_summary(hc_order[:10]),
        "h_causal_top20": _layer_summary(hc_order[:20]),
        "h_ling_fa_t_top10": _layer_summary(ranking_orders["fa_t"][:10]),
        "h_ling_fa_diff_top10": _layer_summary(ranking_orders["fa_diff"][:10]),
        "h_ling_cnp_t_top10": _layer_summary(ranking_orders["cnp_t"][:10]),
        "h_ling_wh_t_top10": _layer_summary(ranking_orders["wh_t"][:10]),
        "h_ling_shared_all3_top10": _layer_summary(ranking_orders["shared_all3_t"][:10]),
        "h_ling_fa_sig_all": _layer_summary(list(sig_sets["fa_good_gt_bad"])),
        "h_ling_cnp_sig_all": _layer_summary(list(sig_sets["cnp_good_gt_bad"])),
        "h_ling_wh_sig_all": _layer_summary(list(sig_sets["wh_good_gt_bad"])),
        "h_ling_shared_all3_all": _layer_summary(list(sig_sets["shared_all3"])),
    }

    # 5. Detailed profile of top-15 H_causal heads across all Step 2B datasets
    top15_cols = [
        "head_id", "layer", "head",
        "combined_norm_wh", "block_norm_wh", "rescue_norm_wh",
        "boundary_region_score", "gap_verb_score",
        "fa_mean_diff", "fa_t", "fa_dz", "fa_sig_good_gt_bad", "fa_sig_bad_gt_good",
        "cnp_mean_diff", "cnp_t", "cnp_sig_good_gt_bad",
        "wh_mean_diff", "wh_t", "wh_sig_good_gt_bad",
        "sig_all3",
    ]
    if quad_decl_df is not None:
        top15_cols.extend(["quad_final_mean_diff", "quad_final_t", "quad_final_sig_good_gt_bad"])
    top15_records = merged[top15_cols].head(15).to_dict(orient="records")

    return {
        "merged_df": merged,
        "summary": {
            "total_heads": total_heads,
            "correlations": correlations,
            "declarative_cross_validation": decl_cross_validation,
            "topk_overlaps": topk_overlaps,
            "significant_set_enrichment": sig_enrichment,
            "layer_profiles": layer_profiles,
            "top15_h_causal_in_h_ling": top15_records,
        },
        "quad_rankings": {
            k: [[l, h] for l, h in v]
            for k, v in ranking_orders.items()
            if k.startswith("quad_")
        },
    }
