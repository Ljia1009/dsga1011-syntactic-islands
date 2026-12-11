"""Stage 2 Comparison Runner: Integrate Step 2B H_ling with Stage 2A H_causal + Matched Declaratives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.head_comparison import (
    compare_h_causal_and_h_ling,
    profile_quadruple_declarative_attention,
)
from src.config import get_data_dir, get_nlp_islands_dir, get_results_dir
from src.data.h_ling_loader import (
    build_h_ling_rankings,
    load_step1_slor_summary,
    load_step2b_global_attention,
    load_step2b_head_table,
    summarize_step2b_all_models,
)
from src.data.quadruples import load_quadruples_jsonl
from src.model_utils import load_gpt2_small
from src.plotting import plot_stage2_comparison


def run(
    batch_size: int = 32,
    device: str | None = None,
    skip_quad_declaratives: bool = False,
) -> dict:
    data_dir = get_data_dir(PROJECT_ROOT)
    nlp_dir = get_nlp_islands_dir(PROJECT_ROOT)
    out_dir = get_results_dir("stage2_comparison", PROJECT_ROOT)

    hc_path = get_results_dir("stage2a_localization", PROJECT_ROOT) / "h_causal_scores.csv"
    hc_df = pd.read_csv(hc_path)

    h_ling_df = load_step2b_head_table(model_name="gpt2-small", nlp_islands_dir=nlp_dir)
    h_ling_rankings = build_h_ling_rankings(model_name="gpt2-small", nlp_islands_dir=nlp_dir)
    step1_slor = load_step1_slor_summary(nlp_islands_dir=nlp_dir)
    step2b_global = load_step2b_global_attention(nlp_islands_dir=nlp_dir)
    step2b_all_models = summarize_step2b_all_models(nlp_islands_dir=nlp_dir)

    quad_decl_info = None
    quad_decl_df = None
    if not skip_quad_declaratives:
        disc_quads = load_quadruples_jsonl(data_dir / "adjunct_quadruples_discovery.jsonl")
        test_quads = load_quadruples_jsonl(data_dir / "adjunct_quadruples_test.jsonl")
        all_quads = disc_quads + test_quads
        if all_quads and all_quads[0].decl_ni:
            model = load_gpt2_small(device=device)
            quad_decl_info = profile_quadruple_declarative_attention(
                model, all_quads, batch_size=batch_size
            )
            quad_decl_df = quad_decl_info["df"]

    comp = compare_h_causal_and_h_ling(
        h_causal_df=hc_df,
        h_ling_df=h_ling_df,
        quad_decl_df=quad_decl_df,
    )

    # Augment h_ling_rankings with matched-quadruple declarative rankings so Stage 3 can use them
    if comp["quad_rankings"]:
        h_ling_rankings["ranked_heads"].update(comp["quad_rankings"])
    if quad_decl_info is not None:
        h_ling_rankings["quad_declarative_global_tests"] = quad_decl_info["global_tests"]
        h_ling_rankings["quad_declarative_sig_counts"] = quad_decl_info["significant_counts"]

    merged_df = comp["merged_df"]
    merged_df.to_csv(out_dir / "head_comparison_table.csv", index=False)
    (out_dir / "h_ling_ranking.json").write_text(
        json.dumps(h_ling_rankings, indent=2), encoding="utf-8"
    )

    full_summary = {
        "model": "gpt2-small",
        "step1_slor_summary": step1_slor,
        "step2b_global_attention": step2b_global,
        "step2b_all_models_head_counts": step2b_all_models,
        "quad_declarative_profile": (
            {
                "n_quadruples": quad_decl_info["n_quadruples"],
                "global_tests": quad_decl_info["global_tests"],
                "significant_counts": quad_decl_info["significant_counts"],
            }
            if quad_decl_info is not None
            else None
        ),
        **comp["summary"],
    }
    (out_dir / "stage2_comparison.json").write_text(
        json.dumps(full_summary, indent=2), encoding="utf-8"
    )

    plot_stage2_comparison(merged_df, full_summary, out_dir)

    # Concise console summary
    c_comb = full_summary["correlations"]["combined_norm_wh"]
    print("[Stage 2 Comparison] H_causal (combined) vs Step 2B H_ling (144 heads, gpt2-small):")
    for key in ("fa_t", "fa_mean_diff", "cnp_t", "wh_t", "mean_dz_all3", "quad_final_t"):
        if key in c_comb:
            r = c_comb[key]
            print(
                f"  vs {key:14s}: Spearman ρ={r['spearman_r']:+.3f} (p={r['spearman_p']:.2e}), "
                f"Pearson r={r['pearson_r']:+.3f} (p={r['pearson_p']:.2e})"
            )
    enr10 = full_summary["significant_set_enrichment"]["top10_h_causal"]
    print("[Stage 2 Comparison] Top-10 H_causal enrichment in Step 2B Holm-significant sets:")
    for sname in ("fa_good_gt_bad", "fa_bad_gt_good", "cnp_good_gt_bad", "wh_good_gt_bad", "shared_all3"):
        e = enr10[sname]
        print(
            f"  {sname:16s} (|S|={e['size_b']:3d}): {e['overlap']:2d}/10 "
            f"(exp={e['expected']:.2f}, fold={e['fold_enrichment']:.2f}x, p={e['p_enrichment']:.3f})"
        )
    if quad_decl_info is not None:
        cv = full_summary["declarative_cross_validation"]["fa_t_vs_quad_final_t"]
        print(
            f"[Stage 2 Comparison] Matched-quadruple declaratives vs Step 2B FA declaratives: "
            f"Spearman ρ={cv['spearman_r']:+.3f} (p={cv['spearman_p']:.2e}), r={cv['pearson_r']:+.3f}"
        )
    print(f"[Stage 2 Comparison] Saved outputs to {out_dir}")
    return full_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 Comparison: H_causal vs Step 2B H_ling")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-quad-declaratives", action="store_true")
    args = parser.parse_args()
    run(args.batch_size, args.device, args.skip_quad_declaratives)
