"""Stage 1 Prerequisite Runner: Generate Token-Aligned 2x2 Quadruples & Verify Behavior on gpt2-small."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SEED, STEP1_CORE_SUBORDINATORS, get_data_dir, get_nlp_islands_dir, get_results_dir
from src.data.h_ling_loader import load_step1_slor_summary
from src.data.quadruples import (
    generate_disjoint_quadruple_splits,
    quadruples_to_token_tensors,
    save_quadruples_jsonl,
)
from src.metrics import bootstrap_ci, paired_ttest_summary
from src.model_utils import load_gpt2_small
from src.patching.activation_patching import evaluate_clean_quadruples
from src.plotting import plot_stage1_behavioral


def run(
    n_discovery: int = 128,
    n_test: int = 128,
    batch_size: int = 32,
    seed: int = SEED,
    device: str | None = None,
) -> dict:
    data_dir = get_data_dir(PROJECT_ROOT)
    out_dir = get_results_dir("stage1_behavioral", PROJECT_ROOT)

    model = load_gpt2_small(device=device)
    discovery, test, metadata = generate_disjoint_quadruple_splits(
        model.tokenizer, n_discovery=n_discovery, n_test=n_test, seed=seed
    )

    save_quadruples_jsonl(discovery, data_dir / "adjunct_quadruples_discovery.jsonl")
    save_quadruples_jsonl(test, data_dir / "adjunct_quadruples_test.jsonl")
    (data_dir / "quadruples_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    summary: dict = {"metadata": metadata}
    all_rows: list[dict] = []

    for split_name, quads in [("discovery", discovery), ("test", test)]:
        bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=model.cfg.device)
        scores = evaluate_clean_quadruples(model, bundle, batch_size=batch_size)

        split_summary = {
            "n": len(quads),
            "wh_lic_ni": bootstrap_ci(scores["wh_lic_ni"], seed=seed),
            "wh_lic_i": bootstrap_ci(scores["wh_lic_i"], seed=seed),
            "island_effect": bootstrap_ci(scores["island_effect"], seed=seed),
            "island_effect_ttest": paired_ttest_summary(scores["island_effect"]),
            "gvo_ni_pos": bootstrap_ci(scores["gvo_ni_pos"], seed=seed),
            "gvo_i_pos": bootstrap_ci(scores["gvo_i_pos"], seed=seed),
            "gvo_wh_lic_ni": bootstrap_ci(scores["gvo_wh_lic_ni"], seed=seed),
            "gvo_wh_lic_i": bootstrap_ci(scores["gvo_wh_lic_i"], seed=seed),
            "gvo_island_effect": bootstrap_ci(scores["gvo_island_effect"], seed=seed),
            "gvo_island_effect_ttest": paired_ttest_summary(scores["gvo_island_effect"]),
            "spill_island_effect": bootstrap_ci(scores["spill_island_effect"], seed=seed),
            "region_island_effect": bootstrap_ci(scores["region_island_effect"], seed=seed),
        }
        summary[split_name] = split_summary

        for idx, q in enumerate(quads):
            all_rows.append({
                "quad_id": q.quad_id,
                "split": split_name,
                "adj_sub": q.adj_sub,
                "ni_verb": q.ni_verb,
                "isl_verb": q.isl_verb,
                "gap_verb": q.gap_verb,
                "post_gap": q.post_gap,
                "wh_lic_ni": float(scores["wh_lic_ni"][idx]),
                "wh_lic_i": float(scores["wh_lic_i"][idx]),
                "island_effect": float(scores["island_effect"][idx]),
                "gvo_ni_pos": float(scores["gvo_ni_pos"][idx]),
                "gvo_i_pos": float(scores["gvo_i_pos"][idx]),
                "gvo_island_effect": float(scores["gvo_island_effect"][idx]),
                "spill_island_effect": float(scores["spill_island_effect"][idx]),
            })

        print(
            f"[Stage 1 | {split_name}] "
            f"Wh-Lic(NI)={split_summary['wh_lic_ni']['mean']:.3f}, "
            f"Wh-Lic(I)={split_summary['wh_lic_i']['mean']:.3f}, "
            f"IE={split_summary['island_effect']['mean']:.3f} "
            f"(t={split_summary['island_effect_ttest']['t_stat']:.2f}, "
            f"p={split_summary['island_effect_ttest']['p_value']:.2e}, "
            f"pos={split_summary['island_effect_ttest']['frac_positive']*100:.1f}%)"
        )
        print(
            f"           GapVsObj(+Wh): NI={split_summary['gvo_ni_pos']['mean']:.3f}, "
            f"I={split_summary['gvo_i_pos']['mean']:.3f}, "
            f"2x2 GvO IE={split_summary['gvo_island_effect']['mean']:.3f}"
        )

    per_example_df = pd.DataFrame(all_rows)
    per_example_df.to_csv(out_dir / "per_example_scores.csv", index=False)

    by_sub = (
        per_example_df.groupby("adj_sub")[["wh_lic_ni", "wh_lic_i", "island_effect", "gvo_island_effect"]]
        .mean()
        .to_dict(orient="index")
    )
    summary["by_subordinator"] = by_sub

    # Breakdown comparing Step 1 core finite-adjunct subordinators (after, before, while) vs extended
    core_mask = per_example_df["adj_sub"].isin(STEP1_CORE_SUBORDINATORS)
    summary["step1_subordinator_comparison"] = {
        "core_subordinators": list(STEP1_CORE_SUBORDINATORS),
        "core_n": int(core_mask.sum()),
        "core_island_effect": bootstrap_ci(per_example_df.loc[core_mask, "island_effect"].to_numpy(), seed=seed),
        "core_ttest": paired_ttest_summary(per_example_df.loc[core_mask, "island_effect"].to_numpy()),
        "other_n": int((~core_mask).sum()),
        "other_island_effect": bootstrap_ci(per_example_df.loc[~core_mask, "island_effect"].to_numpy(), seed=seed),
        "other_ttest": paired_ttest_summary(per_example_df.loc[~core_mask, "island_effect"].to_numpy()),
    }
    nlp_dir = get_nlp_islands_dir(PROJECT_ROOT)
    if nlp_dir.is_dir():
        summary["step1_external_slor_benchmarks"] = load_step1_slor_summary(nlp_dir)

    (out_dir / "behavioral_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_stage1_behavioral(summary, per_example_df, out_dir)
    print(f"[Stage 1] Saved dataset to {data_dir} and behavioral results to {out_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1: Build 2x2 quadruples & verify gpt2-small behavior")
    parser.add_argument("--n-discovery", type=int, default=128)
    parser.add_argument("--n-test", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run(args.n_discovery, args.n_test, args.batch_size, args.seed, args.device)
