"""Stage 2A Runner: Activation Patching Localization of H_causal on Discovery Split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_data_dir, get_results_dir
from src.data.quadruples import load_quadruples_jsonl
from src.model_utils import load_gpt2_small
from src.patching.activation_patching import run_stage2a_activation_patching
from src.plotting import plot_stage2a_localization


def run(batch_size: int = 32, device: str | None = None) -> dict:
    data_dir = get_data_dir(PROJECT_ROOT)
    out_dir = get_results_dir("stage2a_localization", PROJECT_ROOT)
    quads = load_quadruples_jsonl(data_dir / "adjunct_quadruples_discovery.jsonl")

    model = load_gpt2_small(device=device)
    res = run_stage2a_activation_patching(model, quads, batch_size=batch_size, show_progress=True)

    scores_df = res["scores_df"]
    ranking_json = res["ranking_json"]
    arrays = res["arrays"]

    scores_df.to_csv(out_dir / "h_causal_scores.csv", index=False)
    (out_dir / "h_causal_ranking.json").write_text(json.dumps(ranking_json, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "position_patching.npz", **arrays)

    plot_stage2a_localization(arrays, scores_df, ranking_json, out_dir)

    print("[Stage 2A] Top-10 H_causal heads (combined Blocking & Rescuing):")
    for row in scores_df.head(10).itertuples():
        print(
            f"  {row.head_id:5s} | combined={row.combined_norm_wh:+.3f} "
            f"(block={row.block_norm_wh:+.3f}, rescue={row.rescue_norm_wh:+.3f}) | "
            f"boundary={row.boundary_region_score:+.3f}, gap_verb={row.gap_verb_score:+.3f}"
        )
    corr = ranking_json["correlations"]
    print(
        f"[Stage 2A] Blocking vs Rescuing: Spearman ρ={corr['blocking_vs_rescuing_spearman_r']:.3f} "
        f"(p={corr['blocking_vs_rescuing_spearman_p']:.2e}), "
        f"Wh-Lic vs GapVsObj: ρ={corr['wh_lic_vs_gvo_spearman_r']:.3f}"
    )
    sub_c = ranking_json.get("subordinator_consistency", {})
    if sub_c:
        print(
            f"[Stage 2A] Subordinator stability (Step 1 core vs extended): "
            f"Spearman ρ={sub_c['core_vs_other_spearman_r']:.3f} "
            f"(p={sub_c['core_vs_other_spearman_p']:.2e}), "
            f"Top-10 overlap={sub_c['top10_all_vs_core_overlap']}/10"
        )
    print(f"[Stage 2A] Results saved to {out_dir}")
    return ranking_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2A: Activation Patching Localization")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run(args.batch_size, args.device)
