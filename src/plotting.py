"""Publication-quality plotting helpers for Stages 1, 2A, 3.1, 3.2, and 3.3."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import PRIMARY_K, SLOT_INDICES

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_stage1_behavioral(
    summary: dict[str, Any],
    per_example_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot 2x2 Wh-Licensing, GapVsObj, and per-subordinator Island Effect."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel A: Wh-Licensing by split (Non-Island vs Island)
    splits = ["discovery", "test"]
    x = np.arange(len(splits))
    w = 0.34
    ni_means = [summary[s]["wh_lic_ni"]["mean"] for s in splits]
    ni_errs = [1.96 * summary[s]["wh_lic_ni"]["se"] for s in splits]
    i_means = [summary[s]["wh_lic_i"]["mean"] for s in splits]
    i_errs = [1.96 * summary[s]["wh_lic_i"]["se"] for s in splits]

    axes[0].bar(x - w / 2, ni_means, w, yerr=ni_errs, capsize=4, label="Non-Island (Complement)", color="#2b6cb0")
    axes[0].bar(x + w / 2, i_means, w, yerr=i_errs, capsize=4, label="Island (Adjunct)", color="#c53030")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Discovery\n(N=128)", "Test\n(N=128)"])
    axes[0].set_ylabel("Wh-Licensing (nats)")
    axes[0].set_title("A. Wh-Licensing: log P(post-gap | +Wh) - (-Wh)")
    axes[0].legend(frameon=True, fontsize=9)

    # Panel B: Gap-vs-Obj (+Wh) by split
    g_ni = [summary[s]["gvo_ni_pos"]["mean"] for s in splits]
    g_ni_err = [1.96 * summary[s]["gvo_ni_pos"]["se"] for s in splits]
    g_i = [summary[s]["gvo_i_pos"]["mean"] for s in splits]
    g_i_err = [1.96 * summary[s]["gvo_i_pos"]["se"] for s in splits]

    axes[1].bar(x - w / 2, g_ni, w, yerr=g_ni_err, capsize=4, label="Non-Island (+Wh)", color="#2b6cb0")
    axes[1].bar(x + w / 2, g_i, w, yerr=g_i_err, capsize=4, label="Island (+Wh)", color="#c53030")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Discovery", "Test"])
    axes[1].set_ylabel("log P(post-gap) - log P('him')")
    axes[1].set_title("B. Gap vs. Object Logit Diff (+Wh)")
    axes[1].legend(frameon=True, fontsize=9)

    # Panel C: Island Effect by adjunct subordinator (all examples combined)
    sub_order = (
        per_example_df.groupby("adj_sub")["island_effect"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    sns.barplot(
        data=per_example_df,
        x="adj_sub",
        y="island_effect",
        order=sub_order,
        color="#2f855a",
        errorbar=("ci", 95),
        capsize=0.2,
        ax=axes[2],
    )
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xlabel("Adjunct Subordinator")
    axes[2].set_ylabel("Island Effect (nats)")
    axes[2].set_title("C. Island Effect by Subordinator")
    axes[2].tick_params(axis="x", rotation=25)

    fig.suptitle("Stage 1: GPT-2-small Behavioral Verification on Token-Aligned 2×2 Quadruples", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage1_behavioral_summary")


def plot_stage2a_localization(
    arrays: dict[str, np.ndarray],
    scores_df: pd.DataFrame,
    ranking_json: dict[str, Any],
    out_dir: Path,
) -> None:
    """Plot 12x12 Blocking/Rescuing/Combined heatmaps, scatter, and position profiles."""
    block_m = arrays["global_block_wh"]
    rescue_m = arrays["global_rescue_wh"]
    comb_m = arrays["global_combined_wh"]
    vmax = float(max(np.abs(block_m).max(), np.abs(rescue_m).max(), 0.05))

    # Figure 1: Heatmaps + Blocking vs Rescuing scatter
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, mat, title in [
        (axes[0], block_m, "A. Blocking (Island → Non-Island)"),
        (axes[1], rescue_m, "B. Rescuing (Non-Island → Island)"),
        (axes[2], comb_m, "C. Combined H_causal Score"),
    ]:
        sns.heatmap(
            mat,
            cmap="RdBu_r",
            center=0.0,
            vmin=-vmax,
            vmax=vmax,
            ax=ax,
            cbar_kws={"label": "Norm. Island Effect"},
        )
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        ax.set_title(title)

    # Scatter
    axes[3].scatter(scores_df["block_norm_wh"], scores_df["rescue_norm_wh"], alpha=0.65, color="#2b6cb0", s=26)
    for row in scores_df.head(8).itertuples():
        axes[3].annotate(
            row.head_id,
            (row.block_norm_wh, row.rescue_norm_wh),
            fontsize=8,
            xytext=(4, 2),
            textcoords="offset points",
        )
    axes[3].axhline(0, color="gray", lw=0.7, ls="--")
    axes[3].axvline(0, color="gray", lw=0.7, ls="--")
    rho = ranking_json["correlations"]["blocking_vs_rescuing_spearman_r"]
    r_p = ranking_json["correlations"]["blocking_vs_rescuing_pearson_r"]
    axes[3].set_xlabel("Blocking Score (Norm. IE)")
    axes[3].set_ylabel("Rescuing Score (Norm. IE)")
    axes[3].set_title(f"D. Blocking vs. Rescuing\n(Spearman ρ={rho:.3f}, r={r_p:.3f})")

    fig.suptitle("Stage 2A: Causal Localization of Adjunct Island Heads in GPT-2-small (Discovery Split)", y=1.03)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage2a_head_heatmaps")

    # Figure 2: Position-resolved profiles (layer x position heatmaps + top-10 head x position)
    pos_names = [str(p) for p in arrays["position_names"]]
    pos_comb = arrays["pos_combined_wh"]  # [12, 12, n_pos]
    pos_blk = arrays["pos_block_wh"]
    pos_rsc = arrays["pos_rescue_wh"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    # Summed over heads per layer x position
    layer_pos_blk = pos_blk.sum(axis=1)
    layer_pos_rsc = pos_rsc.sum(axis=1)
    vmax_lp = float(max(np.abs(layer_pos_blk).max(), np.abs(layer_pos_rsc).max(), 0.05))

    sns.heatmap(
        layer_pos_blk, cmap="RdBu_r", center=0.0, vmin=-vmax_lp, vmax=vmax_lp,
        xticklabels=pos_names, ax=axes[0], cbar_kws={"label": "Sum Norm. IE"},
    )
    axes[0].set_title("A. Blocking by Layer × Position")
    axes[0].set_ylabel("Layer")
    axes[0].tick_params(axis="x", rotation=28)

    sns.heatmap(
        layer_pos_rsc, cmap="RdBu_r", center=0.0, vmin=-vmax_lp, vmax=vmax_lp,
        xticklabels=pos_names, ax=axes[1], cbar_kws={"label": "Sum Norm. IE"},
    )
    axes[1].set_title("B. Rescuing by Layer × Position")
    axes[1].set_ylabel("Layer")
    axes[1].tick_params(axis="x", rotation=28)

    # Top-12 heads across positions
    top12 = scores_df.head(12)
    top_mat = np.array([
        [pos_comb[int(r.layer), int(r.head), pi] for pi in range(len(pos_names))]
        for r in top12.itertuples()
    ])
    vmax_t = float(max(np.abs(top_mat).max(), 0.05))
    sns.heatmap(
        top_mat, cmap="RdBu_r", center=0.0, vmin=-vmax_t, vmax=vmax_t,
        xticklabels=pos_names, yticklabels=top12["head_id"].tolist(),
        annot=True, fmt=".2f", annot_kws={"size": 8}, ax=axes[2],
    )
    axes[2].set_title("C. Top-12 H_causal Heads by Position")
    axes[2].tick_params(axis="x", rotation=28)

    fig.suptitle("Stage 2A: Position-Resolved Causal Localization (main_verb → post_gap)", y=1.03)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage2a_position_profiles")


def plot_stage2_comparison(
    merged_df: pd.DataFrame,
    summary: dict[str, Any],
    out_dir: Path,
) -> None:
    """Plot Stage 2 Comparison: 12x12 heatmaps, scatters, cross-validation, and layer profiles."""
    n_layers = int(merged_df["layer"].max()) + 1
    n_heads = int(merged_df["head"].max()) + 1
    top10_hc = set(
        (int(r.layer), int(r.head))
        for r in merged_df.sort_values("combined_norm_wh", ascending=False).head(10).itertuples()
    )

    def _to_grid(col: str) -> np.ndarray:
        mat = np.zeros((n_layers, n_heads), dtype=np.float64)
        for r in merged_df.itertuples():
            mat[int(r.layer), int(r.head)] = float(getattr(r, col))
        return mat

    # Figure 1: Side-by-side 12x12 heatmaps
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.8))
    specs = [
        ("combined_norm_wh", "A. Stage 2A: H_causal\n(Combined Norm. IE)", "Norm. IE"),
        ("fa_t", "B. Step 2B: H_ling Finite Adjunct\n(Declarative Good − Bad t-stat)", "Paired t-stat"),
        ("cnp_t", "C. Step 2B: H_ling Complex NP\n(Declarative Good − Bad t-stat)", "Paired t-stat"),
        ("wh_t", "D. Step 2B: H_ling Wh-Island\n(Declarative Good − Bad t-stat)", "Paired t-stat"),
    ]
    for ax, (col, title, cbar_lbl) in zip(axes, specs):
        mat = _to_grid(col)
        vm = float(max(np.abs(mat).max(), 0.05))
        sns.heatmap(
            mat, cmap="RdBu_r", center=0.0, vmin=-vm, vmax=vm, ax=ax,
            cbar_kws={"label": cbar_lbl},
        )
        # Outline top-10 H_causal heads on every heatmap
        for l, h in top10_hc:
            ax.add_patch(plt.Rectangle((h, l), 1, 1, fill=False, edgecolor="black", lw=1.6))
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        ax.set_title(title, fontsize=10.5)

    fig.suptitle(
        "Stage 2 Comparison: H_causal vs. Step 2B Declarative Attention H_ling (black boxes = Top-10 H_causal)",
        y=1.04,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage2_comparison_heatmaps")

    # Figure 2: Scatters + Cross-validation + Layer distribution
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    top10_df = merged_df.sort_values("combined_norm_wh", ascending=False).head(10)
    corrs = summary["correlations"]["combined_norm_wh"]

    # Panel A: H_causal vs H_ling Finite Adjunct
    ax = axes[0, 0]
    ax.scatter(merged_df["fa_t"], merged_df["combined_norm_wh"], alpha=0.55, s=26, color="#4a5568", label="Other heads")
    ax.scatter(top10_df["fa_t"], top10_df["combined_norm_wh"], s=54, color="#c53030", zorder=5, label="Top-10 H_causal")
    for r in top10_df.head(8).itertuples():
        ax.annotate(r.head_id, (r.fa_t, r.combined_norm_wh), fontsize=8, xytext=(4, 2), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    c_fa = corrs["fa_t"]
    ax.set_xlabel("Step 2B Finite Adjunct Declarative t-stat (Good − Bad)")
    ax.set_ylabel("Stage 2A H_causal Score (Combined Norm. IE)")
    ax.set_title(f"A. H_causal vs. H_ling (Finite Adjunct)\nSpearman ρ={c_fa['spearman_r']:+.3f} (p={c_fa['spearman_p']:.2g}), r={c_fa['pearson_r']:+.3f}")
    ax.legend(fontsize=8.5, frameon=True)

    # Panel B: H_causal vs H_ling Complex NP
    ax = axes[0, 1]
    ax.scatter(merged_df["cnp_t"], merged_df["combined_norm_wh"], alpha=0.55, s=26, color="#4a5568")
    ax.scatter(top10_df["cnp_t"], top10_df["combined_norm_wh"], s=54, color="#c53030", zorder=5)
    for r in top10_df.head(8).itertuples():
        ax.annotate(r.head_id, (r.cnp_t, r.combined_norm_wh), fontsize=8, xytext=(4, 2), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    c_cnp = corrs["cnp_t"]
    ax.set_xlabel("Step 2B Complex NP Declarative t-stat (Good − Bad)")
    ax.set_ylabel("Stage 2A H_causal Score (Combined Norm. IE)")
    ax.set_title(f"B. H_causal vs. H_ling (Complex NP)\nSpearman ρ={c_cnp['spearman_r']:+.3f} (p={c_cnp['spearman_p']:.2g}), r={c_cnp['pearson_r']:+.3f}")

    # Panel C: H_causal vs H_ling Wh-Island (Step 2B paired t-test)
    ax = axes[1, 0]
    c_wh = corrs["wh_t"]
    ax.scatter(merged_df["wh_t"], merged_df["combined_norm_wh"], alpha=0.55, s=26, color="#4a5568")
    ax.scatter(top10_df["wh_t"], top10_df["combined_norm_wh"], s=54, color="#c53030", zorder=5)
    for r in top10_df.head(8).itertuples():
        ax.annotate(r.head_id, (r.wh_t, r.combined_norm_wh), fontsize=8, xytext=(4, 2), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel("Step 2B Wh-Island Declarative t-stat (Good − Bad)")
    ax.set_ylabel("Stage 2A H_causal Score (Combined Norm. IE)")
    ax.set_title(f"C. H_causal vs. H_ling (Wh-Island)\nSpearman ρ={c_wh['spearman_r']:+.3f} (p={c_wh['spearman_p']:.2g}), r={c_wh['pearson_r']:+.3f}")

    # Panel D: Layer profile comparison
    ax = axes[1, 1]
    layers = np.arange(n_layers)
    lp = summary["layer_profiles"]
    hc_frac = np.array(lp["h_causal_top10"]["per_layer"], dtype=float) / max(lp["h_causal_top10"]["count"], 1)
    fa_frac = np.array(lp["h_ling_fa_t_top10"]["per_layer"], dtype=float) / max(lp["h_ling_fa_t_top10"]["count"], 1)
    s3_frac = np.array(lp["h_ling_shared_all3_all"]["per_layer"], dtype=float) / max(lp["h_ling_shared_all3_all"]["count"], 1)
    w = 0.27
    ax.bar(layers - w, hc_frac, w, color="#c53030", label=f"Top-10 H_causal (μ={lp['h_causal_top10']['mean_layer']:.1f})")
    ax.bar(layers, fa_frac, w, color="#2b6cb0", label=f"Top-10 H_ling FA (μ={lp['h_ling_fa_t_top10']['mean_layer']:.1f})")
    ax.bar(layers + w, s3_frac, w, color="#2f855a", label=f"All-3 Shared H_ling (n={lp['h_ling_shared_all3_all']['count']}, μ={lp['h_ling_shared_all3_all']['mean_layer']:.1f})")
    ax.set_xticks(layers)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Fraction of Heads in Set")
    ax.set_title("D. Layer Distribution: H_causal vs. Step 2B H_ling")
    ax.legend(fontsize=8.2, frameon=True)

    fig.suptitle("Stage 2 Comparison: Alignment & Dissociation Between Causal and Declarative-Attention Heads", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage2_comparison_scatter_overlap")


def plot_stage3_1_topk(topk_json: dict[str, Any], out_dir: Path) -> None:
    """Plot Top-k Blocking and Rescuing curves vs Random-k and Layer-Matched Random-k."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    modes = [("all_positions", "All Token Positions"), ("key_positions", "Key Positions (Boundary + Gap Verb)")]
    directions = [("blocking", "Blocking (Island → Non-Island)"), ("rescuing", "Rescuing (Non-Island → Island)")]
    head_name = topk_json["head_set_name"]

    for row_i, (mode_key, mode_title) in enumerate(modes):
        recs = topk_json["modes"][mode_key]
        ks = [r["k"] for r in recs]
        for col_i, (dir_key, dir_title) in enumerate(directions):
            ax = axes[row_i, col_i]
            obs = [r["target"][dir_key]["norm_wh_lic"] for r in recs]
            r_mean = [r["random_control"][f"{dir_key}_norm_wh"]["mean"] for r in recs]
            r_lo = [r["random_control"][f"{dir_key}_norm_wh"]["ci_low"] for r in recs]
            r_hi = [r["random_control"][f"{dir_key}_norm_wh"]["ci_high"] for r in recs]
            lm_mean = [r["layer_matched_control"][f"{dir_key}_norm_wh"]["mean"] for r in recs]
            lm_lo = [r["layer_matched_control"][f"{dir_key}_norm_wh"]["ci_low"] for r in recs]
            lm_hi = [r["layer_matched_control"][f"{dir_key}_norm_wh"]["ci_high"] for r in recs]

            ax.plot(ks, obs, marker="o", lw=2.2, color="#c53030", label=f"Top-k {head_name}")
            ax.plot(ks, lm_mean, marker="s", lw=1.6, ls="--", color="#2b6cb0", label="Layer-Matched Random-k")
            ax.fill_between(ks, lm_lo, lm_hi, color="#2b6cb0", alpha=0.18)
            ax.plot(ks, r_mean, marker="^", lw=1.6, ls=":", color="#4a5568", label="Uniform Random-k")
            ax.fill_between(ks, r_lo, r_hi, color="#4a5568", alpha=0.16)

            ax.axhline(0, color="black", lw=0.7)
            ax.axhline(1.0, color="green", lw=0.8, ls="--", alpha=0.5, label="Full Island Effect (1.0)")
            ax.set_xlabel("Number of Patched Heads (k)")
            ax.set_ylabel("Normalized Wh-Licensing Shift")
            ax.set_title(f"{dir_title}\n[{mode_title}]")
            ax.set_xticks(ks)
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=8.5, frameon=True)

    fig.suptitle("Stage 3.1: Held-Out Top-k Head-Output Patching vs. Random Baselines (Test Split)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage3_1_topk_curves")


def plot_stage3_1_head_to_head(h2h_json: dict[str, Any], out_dir: Path) -> None:
    """Plot Stage 3.1 Head-to-Head Comparison: H_causal vs. Step 2B H_ling variants."""
    head_sets = h2h_json["head_sets"]
    primary_k = int(h2h_json.get("primary_k", PRIMARY_K))

    # Figure 1: Multi-curve k-sweep comparing H_causal vs Step 2B paired t-test H_ling rankings
    curve_specs = [
        ("H_causal", "H_causal (Stage 2A)", "#c53030", "o", "-", 2.4),
        ("H_ling_fa_t", "H_ling FA (t-stat)", "#2b6cb0", "s", "-", 1.9),
        ("H_ling_shared_all3", "H_ling Shared (All 3)", "#2f855a", "^", "-", 1.9),
        ("H_ling_cnp_t", "H_ling Complex NP (t)", "#d69e2e", "v", "-.", 1.7),
        ("H_ling_wh_t", "H_ling Wh-Island (t)", "#805ad5", "P", ":", 1.6),
    ]
    present_curves = [c for c in curve_specs if c[0] in head_sets]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    modes = [("all_positions", "All Token Positions"), ("key_positions", "Key Positions (Boundary + Gap Verb)")]
    directions = [("blocking", "Blocking (Island → Non-Island)"), ("rescuing", "Rescuing (Non-Island → Island)")]

    for ri, (mkey, mtitle) in enumerate(modes):
        ref_recs = head_sets["H_causal"]["modes"][mkey]
        ks = [r["k"] for r in ref_recs]
        for ci, (dkey, dtitle) in enumerate(directions):
            ax = axes[ri, ci]
            r_mean = [r["random_control"][f"{dkey}_norm_wh"]["mean"] for r in ref_recs]
            r_lo = [r["random_control"][f"{dkey}_norm_wh"]["ci_low"] for r in ref_recs]
            r_hi = [r["random_control"][f"{dkey}_norm_wh"]["ci_high"] for r in ref_recs]
            ax.plot(ks, r_mean, color="#718096", ls=":", lw=1.5, label="Uniform Random-k")
            ax.fill_between(ks, r_lo, r_hi, color="#718096", alpha=0.16)

            for sname, slabel, color, marker, ls, lw in present_curves:
                recs = head_sets[sname]["modes"][mkey]
                vals = [r["target"][dkey]["norm_wh_lic"] for r in recs]
                ax.plot(ks, vals, marker=marker, color=color, ls=ls, lw=lw, label=slabel)

            ax.axhline(0, color="black", lw=0.7)
            ax.axhline(1.0, color="green", lw=0.8, ls="--", alpha=0.45)
            ax.set_xlabel("Number of Patched Heads (k)")
            ax.set_ylabel("Normalized Wh-Licensing Shift")
            ax.set_title(f"{dtitle}\n[{mtitle}]")
            ax.set_xticks(ks)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=8.0, frameon=True, loc="upper left")

    fig.suptitle("Stage 3.1: Held-Out Top-k Patching — H_causal vs. Step 2B H_ling Variants (Test Split)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage3_1_h_causal_vs_h_ling_curves")

    # Figure 2: Primary k=10 bar chart + Full Significant Sets (Step 2B paired t-test sets only)
    order = [
        ("H_causal", f"H_causal (k={primary_k})"),
        ("H_ling_fa_t", f"H_ling FA t (k={primary_k})"),
        ("H_ling_fa_bad_gt_good", f"H_ling FA bad>good (k={primary_k})"),
        ("H_ling_shared_all3", f"H_ling All-3 Shared (k={primary_k})"),
        ("H_ling_cnp_t", f"H_ling Complex NP (k={primary_k})"),
        ("H_ling_wh_t", f"H_ling Wh-Island (k={primary_k})"),
    ]
    labels, blk_vals, rsc_vals, blk_rand, rsc_rand = [], [], [], [], []
    for sname, slbl in order:
        if sname not in head_sets:
            continue
        r10 = next(r for r in head_sets[sname]["modes"]["all_positions"] if r["k"] == primary_k)
        labels.append(slbl)
        blk_vals.append(r10["target"]["blocking"]["norm_wh_lic"])
        rsc_vals.append(r10["target"]["rescuing"]["norm_wh_lic"])
        blk_rand.append(r10["random_control"]["blocking_norm_wh"]["mean"])
        rsc_rand.append(r10["random_control"]["rescuing_norm_wh"]["mean"])

    for fs_name, fs_lbl in [
        ("H_ling_fa_sig_all", "All H_ling FA sig"),
        ("H_ling_shared_all3_all", "All H_ling Shared-3"),
    ]:
        if fs_name in h2h_json.get("full_significant_sets", {}):
            fd = h2h_json["full_significant_sets"][fs_name]
            m = fd["modes"]["all_positions"]
            labels.append(f"{fs_lbl} (n={fd['n_heads']})")
            blk_vals.append(m["target"]["blocking"]["norm_wh_lic"])
            rsc_vals.append(m["target"]["rescuing"]["norm_wh_lic"])
            blk_rand.append(m["random_control"]["blocking_norm_wh"]["mean"])
            rsc_rand.append(m["random_control"]["rescuing_norm_wh"]["mean"])

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), sharey=True)
    y = np.arange(len(labels))
    h = 0.36
    axes[0].barh(y - h / 2, blk_vals, h, color="#c53030", label="Observed Head Set")
    axes[0].barh(y + h / 2, blk_rand, h, color="#a0aec0", label="Size-Matched Random Mean")
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].axvline(1.0, color="green", lw=0.8, ls="--", alpha=0.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Normalized Blocking Effect (I → NI)")
    axes[0].set_title("A. Blocking Direction (All Positions)")
    axes[0].legend(fontsize=8.5, frameon=True)

    axes[1].barh(y - h / 2, rsc_vals, h, color="#2b6cb0", label="Observed Head Set")
    axes[1].barh(y + h / 2, rsc_rand, h, color="#a0aec0", label="Size-Matched Random Mean")
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].axvline(1.0, color="green", lw=0.8, ls="--", alpha=0.5)
    axes[1].set_xlabel("Normalized Rescuing Effect (NI → I)")
    axes[1].set_title("B. Rescuing Direction (All Positions)")
    axes[1].legend(fontsize=8.5, frameon=True)

    fig.suptitle(f"Stage 3.1: Direct Causal Head-to-Head Comparison (k={primary_k} & Full Step 2B Sets, Test Split)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage3_1_k10_head_to_head")


def plot_stage3_2_mechanisms(
    pv_results: dict[str, Any],
    path_results: dict[str, Any],
    out_dir: Path,
) -> None:
    """Plot Pattern-vs-Value decomposition, attention profiles, and Q/K/V Path Patching."""
    # Figure 1: Pattern vs Value (joint + per-head)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    modes = ["full_z", "pattern_only", "value_only"]
    mode_labels = ["Full Output (z)", "Pattern Only (A)", "Value Only (V)"]
    colors = ["#2d3748", "#3182ce", "#dd6b20"]

    # Panel A: Joint top-k
    x = np.arange(2)
    w = 0.25
    for mi, (m, lbl, c) in enumerate(zip(modes, mode_labels, colors)):
        vals = [
            pv_results["joint"][m]["blocking"]["norm_wh_lic"],
            pv_results["joint"][m]["rescuing"]["norm_wh_lic"],
        ]
        axes[0].bar(x + (mi - 1) * w, vals, w, label=lbl, color=c)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Blocking\n(I → NI)", "Rescuing\n(NI → I)"])
    axes[0].set_ylabel("Normalized Wh-Licensing Effect")
    axes[0].set_title(f"A. Joint Top-{len(pv_results['top_heads'])} Heads: Full vs. Pattern vs. Value")
    axes[0].legend(fontsize=8.5)

    # Panel B: Per-head Blocking decomposition
    per_h = pv_results["per_head"]
    h_labels = [d["head_id"] for d in per_h]
    xh = np.arange(len(h_labels))
    for mi, (m, lbl, c) in enumerate(zip(modes, mode_labels, colors)):
        vals = [d["modes"][m]["blocking"]["norm_wh_lic"] for d in per_h]
        axes[1].bar(xh + (mi - 1) * w, vals, w, label=lbl, color=c)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels(h_labels, rotation=35)
    axes[1].set_ylabel("Normalized Blocking Effect")
    axes[1].set_title("B. Per-Head Decomposition (Blocking)")

    # Panel C: Per-head Rescuing decomposition
    for mi, (m, lbl, c) in enumerate(zip(modes, mode_labels, colors)):
        vals = [d["modes"][m]["rescuing"]["norm_wh_lic"] for d in per_h]
        axes[2].bar(xh + (mi - 1) * w, vals, w, label=lbl, color=c)
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xticks(xh)
    axes[2].set_xticklabels(h_labels, rotation=35)
    axes[2].set_ylabel("Normalized Rescuing Effect")
    axes[2].set_title("C. Per-Head Decomposition (Rescuing)")

    fig.suptitle("Stage 3.2A: Attention-Pattern (Routing) vs. Value-Vector Patching (Test Split)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage3_2_pattern_vs_value")

    # Figure 2: Attention difference heatmaps for top-4 causal heads (NI+ minus I+)
    slot_labels = [k for k, _ in sorted(SLOT_INDICES.items(), key=lambda kv: kv[1])]
    mean_maps = pv_results["mean_attention_maps"]
    top4 = [d["head_id"] for d in per_h[:4]]
    fig, axes = plt.subplots(1, len(top4), figsize=(4.8 * len(top4), 4.4))
    if len(top4) == 1:
        axes = [axes]
    for ax, hid in zip(axes, top4):
        diff = mean_maps[f"{hid}_ni_pos"] - mean_maps[f"{hid}_i_pos"]
        vm = float(max(np.abs(diff).max(), 0.05))
        sns.heatmap(
            diff, cmap="RdBu_r", center=0.0, vmin=-vm, vmax=vm,
            xticklabels=slot_labels, yticklabels=slot_labels, ax=ax,
            cbar_kws={"label": "Attn(NI+) - Attn(I+)"},
        )
        ax.set_title(f"{hid}: NI(+Wh) − Island(+Wh)")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Stage 3.2A: Mean Attention Shift (Non-Island +Wh minus Island +Wh) for Top-4 Heads", y=1.03)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage3_2_attention_diffs")

    # Figure 3: Path Patching (Group Q/K/QK/V/Direct + Pairwise matrices)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    channels = ["direct", "q", "k", "qk", "v"]
    ch_labels = ["Direct\n(to logits)", "Q\n(Query)", "K\n(Key)", "Q+K\n(Routing)", "V\n(Value)"]
    grp = path_results["group_results"]["freeze_mlps_false"]
    xc = np.arange(len(channels))
    w = 0.35
    blk_v = [grp[c]["blocking"]["norm_wh_lic"] for c in channels]
    rsc_v = [grp[c]["rescuing"]["norm_wh_lic"] for c in channels]
    axes[0].bar(xc - w / 2, blk_v, w, label="Blocking (I→NI)", color="#c53030")
    axes[0].bar(xc + w / 2, rsc_v, w, label="Rescuing (NI→I)", color="#2b6cb0")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(ch_labels)
    axes[0].set_ylabel("Normalized Wh-Licensing Shift")
    axes[0].set_title("A. Group Path Patching\n(Early Senders → Late Receivers)")
    axes[0].legend(fontsize=8.5)

    s_labels = [f"L{l}H{h}" for l, h in path_results["early_senders"]]
    r_labels = [f"L{l}H{h}" for l, h in path_results["late_receivers"]]
    pw = path_results["pairwise_matrices"]
    # Plot combined (0.5*(blocking + rescuing)) pairwise matrices for Q, K, V
    comb_mats = {ch: 0.5 * (pw["blocking"][ch] + pw["rescuing"][ch]) for ch in ("q", "k", "v")}
    vmax_pw = float(max(max(np.abs(m).max() for m in comb_mats.values()), 0.02))

    for ax, ch, title in [
        (axes[1], "q", "B. Pairwise S → R via Q"),
        (axes[2], "k", "C. Pairwise S → R via K"),
        (axes[3], "v", "D. Pairwise S → R via V"),
    ]:
        sns.heatmap(
            comb_mats[ch], cmap="RdBu_r", center=0.0, vmin=-vmax_pw, vmax=vmax_pw,
            xticklabels=r_labels, yticklabels=s_labels, annot=True, fmt=".3f",
            annot_kws={"size": 8}, ax=ax,
        )
        ax.set_xlabel("Late Receiver Head")
        ax.set_ylabel("Early Sender Head")
        ax.set_title(title)

    fig.suptitle("Stage 3.2B: Path Patching from Early Boundary Senders to Late Gap-Verb Receivers", y=1.03)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage3_2_path_patching")

    # Figure 4 (if Step 2B H_ling mechanism comparisons are present): H_causal vs H_ling Pattern/Value & Senders
    hl_pv = {
        k: v for k, v in pv_results.get("h_ling_comparisons", {}).items()
        if "diff" not in k and "quad" not in k
    }
    hl_path = {
        k: v for k, v in path_results.get("h_ling_sender_comparisons", {}).items()
        if "diff" not in k and "quad" not in k
    }
    if hl_pv:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))
        set_entries = [("H_causal", pv_results["joint"])] + [
            (k, v["joint"]) for k, v in hl_pv.items()
        ]
        s_names = [k.replace("H_ling_", "H_ling\n") for k, _ in set_entries]
        xs = np.arange(len(s_names))
        w = 0.25
        for ax, dir_key, title in [
            (axes[0], "blocking", "A. Blocking: Pattern vs. Value (Top-10)"),
            (axes[1], "rescuing", "B. Rescuing: Pattern vs. Value (Top-10)"),
        ]:
            for mi, (m, lbl, c) in enumerate(zip(modes, mode_labels, colors)):
                vals = [j[m][dir_key]["norm_wh_lic"] for _, j in set_entries]
                ax.bar(xs + (mi - 1) * w, vals, w, label=lbl, color=c)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xticks(xs)
            ax.set_xticklabels(s_names, fontsize=8.5)
            ax.set_ylabel("Normalized Wh-Licensing Shift")
            ax.set_title(title)
            if dir_key == "blocking":
                ax.legend(fontsize=8.2)

        # Panel C: Early Sender Path Patching (Blocking via Direct, Q+K, V)
        ax = axes[2]
        sender_entries = [("H_causal\nEarly-5", path_results["group_results"]["freeze_mlps_false"])]
        for hk, hv in hl_path.items():
            sender_entries.append((hk.replace("_early", "").replace("H_ling_", "H_ling\n"), hv["group_results"]["freeze_mlps_false"]))
        xp = np.arange(len(sender_entries))
        p_channels = [("direct", "Direct", "#4a5568"), ("qk", "Q+K (Routing)", "#3182ce"), ("v", "V (Value)", "#dd6b20")]
        for mi, (ch, lbl, c) in enumerate(p_channels):
            vals = [g[ch]["blocking"]["norm_wh_lic"] for _, g in sender_entries]
            ax.bar(xp + (mi - 1) * w, vals, w, label=lbl, color=c)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(xp)
        ax.set_xticklabels([n for n, _ in sender_entries], fontsize=8.5)
        ax.set_ylabel("Normalized Blocking Path Effect")
        ax.set_title("C. Early Senders → Late Receivers (Blocking)")
        ax.legend(fontsize=8.2)

        fig.suptitle("Stage 3.2: Mechanistic Comparison — H_causal vs. Step 2B H_ling (Test Split)", y=1.02)
        fig.tight_layout()
        _save_fig(fig, out_dir / "stage3_2_h_causal_vs_h_ling_mechanisms")


def plot_stage3_3_transfer(transfer_json: dict[str, Any], out_dir: Path) -> None:
    """Plot Stage 3.3 cross-island mean ablation results (H_causal & Step 2B H_ling across all paradigms)."""
    paradigm_order = [
        "finite_adjunct_balanced",
        "adjunct_island",
        "complex_NP_island",
        "wh_island",
        "non_island_control",
    ]
    paradigm_titles = {
        "finite_adjunct_balanced": "Finite Adjunct\n(Step 1, N=680)",
        "adjunct_island": "BLiMP Adjunct\n(Orig., N=1000)",
        "complex_NP_island": "Complex NP\n(Island, N=1000)",
        "wh_island": "Wh-Island\n(Step 1, N=1000)",
        "non_island_control": "SV Agreement\n(Control, N=1000)",
    }
    present = [p for p in paradigm_order if p in transfer_json["paradigms"]]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.2))
    x = np.arange(len(present))
    w = 0.26

    # Panel A: SLOR Accuracy drop at primary k=10
    hc_acc, lm_acc, lm_err, r_acc, r_err = [], [], [], [], []
    hc_slor, lm_slor, lm_slor_err, r_slor, r_slor_err = [], [], [], [], []
    for p in present:
        recs = transfer_json["paradigms"][p]["ablations_by_k"]
        rec10 = next((r for r in recs if r["k"] == PRIMARY_K), recs[0])
        hc_acc.append(rec10["h_causal"]["drop_acc_slor"] * 100.0)
        lm_acc.append(rec10["layer_matched_control"]["drop_acc_slor"]["mean"] * 100.0)
        lm_err.append(rec10["layer_matched_control"]["drop_acc_slor"]["std"] * 100.0)
        r_acc.append(rec10["random_control"]["drop_acc_slor"]["mean"] * 100.0)
        r_err.append(rec10["random_control"]["drop_acc_slor"]["std"] * 100.0)

        hc_slor.append(rec10["h_causal"]["drop_delta_slor"])
        lm_slor.append(rec10["layer_matched_control"]["drop_delta_slor"]["mean"])
        lm_slor_err.append(rec10["layer_matched_control"]["drop_delta_slor"]["std"])
        r_slor.append(rec10["random_control"]["drop_delta_slor"]["mean"])
        r_slor_err.append(rec10["random_control"]["drop_delta_slor"]["std"])

    axes[0].bar(x - w, hc_acc, w, label=f"H_causal (k={PRIMARY_K})", color="#c53030")
    axes[0].bar(x, lm_acc, w, yerr=lm_err, capsize=4, label="Layer-Matched Random", color="#2b6cb0")
    axes[0].bar(x + w, r_acc, w, yerr=r_err, capsize=4, label="Uniform Random", color="#718096")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([paradigm_titles[p] for p in present], fontsize=8.8)
    axes[0].set_ylabel("SLOR Accuracy Change (% pts)")
    axes[0].set_title(f"A. Accuracy Change (Mean Ablation, k={PRIMARY_K})")
    axes[0].legend(fontsize=8.5)

    # Panel B: Delta SLOR drop at primary k=10
    axes[1].bar(x - w, hc_slor, w, label=f"H_causal (k={PRIMARY_K})", color="#c53030")
    axes[1].bar(x, lm_slor, w, yerr=lm_slor_err, capsize=4, label="Layer-Matched Random", color="#2b6cb0")
    axes[1].bar(x + w, r_slor, w, yerr=r_slor_err, capsize=4, label="Uniform Random", color="#718096")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([paradigm_titles[p] for p in present], fontsize=8.8)
    axes[1].set_ylabel("Change in ΔSLOR (nats / word)")
    axes[1].set_title(f"B. ΔSLOR Change (Mean Ablation, k={PRIMARY_K})")

    # Panel C: Excess Delta SLOR drop across k sweep for each paradigm
    p_colors = {
        "finite_adjunct_balanced": "#9b2c2c",
        "adjunct_island": "#e53e3e",
        "complex_NP_island": "#d69e2e",
        "wh_island": "#805ad5",
        "non_island_control": "#2f855a",
    }
    for p in present:
        recs = transfer_json["paradigms"][p]["ablations_by_k"]
        ks = [r["k"] for r in recs]
        excess_drop = [
            r["h_causal"]["drop_delta_slor"] - r["layer_matched_control"]["drop_delta_slor"]["mean"]
            for r in recs
        ]
        axes[2].plot(
            ks, excess_drop, marker="o", lw=2.0, color=p_colors.get(p, "#2d3748"),
            label=paradigm_titles[p].replace("\n", " "),
        )
    axes[2].axhline(0, color="black", lw=0.8, ls="--")
    axes[2].set_xlabel("Number of Mean-Ablated Heads (k)")
    axes[2].set_ylabel("Excess ΔSLOR Drop (H_causal − Layer-Matched Rand)")
    axes[2].set_title("C. Specificity Across k (More Negative = Specific)")
    axes[2].legend(fontsize=8.0)

    fig.suptitle("Stage 3.3: Cross-Island Transfer via Mean Ablation (Step 1 Brown Word-Level SLOR)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir / "stage3_3_cross_island_transfer")

    # Figure 2: H_causal vs Step 2B H_ling head sets across all 5 paradigms at k=10
    first_rec10 = next(
        r for r in transfer_json["paradigms"][present[0]]["ablations_by_k"] if r["k"] == PRIMARY_K
    )
    if "h_ling_ablations" in first_rec10:
        fig, axes = plt.subplots(1, 2, figsize=(17.5, 5.4))
        comp_specs = [
            ("h_causal", f"H_causal (k={PRIMARY_K})", "#c53030"),
            ("h_ling_fa_t", f"H_ling FA t (k={PRIMARY_K})", "#2b6cb0"),
            ("h_ling_shared_all3", f"H_ling Shared-3 (k={PRIMARY_K})", "#2f855a"),
            ("h_ling_cnp_t", f"H_ling CNP t (k={PRIMARY_K})", "#d69e2e"),
            ("h_ling_wh_t", f"H_ling WH t (k={PRIMARY_K})", "#805ad5"),
            ("random", f"Uniform Random (k={PRIMARY_K})", "#a0aec0"),
        ]
        present_specs = [
            s for s in comp_specs
            if s[0] in ("h_causal", "random") or s[0] in first_rec10["h_ling_ablations"]
        ]
        n_bars = len(present_specs)
        bw = 0.80 / n_bars
        for ax, metric_key, ylabel, title, scale in [
            (axes[0], "drop_acc_slor", "SLOR Accuracy Change (% pts)", f"A. SLOR Accuracy Change (k={PRIMARY_K})", 100.0),
            (axes[1], "drop_delta_slor", "Change in ΔSLOR (nats / word)", f"B. ΔSLOR Change (k={PRIMARY_K})", 1.0),
        ]:
            for bi, (skey, slbl, col) in enumerate(present_specs):
                vals = []
                errs = []
                for p in present:
                    recs = transfer_json["paradigms"][p]["ablations_by_k"]
                    rec10 = next(r for r in recs if r["k"] == PRIMARY_K)
                    if skey == "h_causal":
                        vals.append(rec10["h_causal"][metric_key] * scale)
                        errs.append(0.0)
                    elif skey == "random":
                        vals.append(rec10["random_control"][metric_key]["mean"] * scale)
                        errs.append(rec10["random_control"][metric_key]["std"] * scale)
                    else:
                        vals.append(rec10["h_ling_ablations"][skey][metric_key] * scale)
                        errs.append(0.0)
                offset = (bi - (n_bars - 1) / 2.0) * bw
                if skey == "random":
                    ax.bar(x + offset, vals, bw, yerr=errs, capsize=3, label=slbl, color=col)
                else:
                    ax.bar(x + offset, vals, bw, label=slbl, color=col)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels([paradigm_titles[p] for p in present], fontsize=8.8)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            if metric_key == "drop_acc_slor":
                ax.legend(fontsize=7.8, ncol=2, frameon=True)

        fig.suptitle(f"Stage 3.3: Mean Ablation Transfer — H_causal vs. Step 2B H_ling Sets (k={PRIMARY_K})", y=1.02)
        fig.tight_layout()
        _save_fig(fig, out_dir / "stage3_3_h_causal_vs_h_ling_transfer")
