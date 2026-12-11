"""Stage 3.1 Runner: Held-Out Top-k Head-Output Patching Comparing H_causal vs. Step 2B H_ling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_TOP_KS, PRIMARY_K, SEED, get_data_dir, get_nlp_islands_dir, get_results_dir
from src.data.h_ling_loader import build_h_ling_rankings
from src.data.quadruples import load_quadruples_jsonl
from src.model_utils import load_gpt2_small
from src.patching.topk_patching import run_stage3_1_head_to_head, run_stage3_1_topk_patching
from src.plotting import plot_stage3_1_head_to_head, plot_stage3_1_topk


def _load_h_ling_data() -> dict:
    comp_path = get_results_dir("stage2_comparison", PROJECT_ROOT) / "h_ling_ranking.json"
    if comp_path.is_file():
        return json.loads(comp_path.read_text(encoding="utf-8"))
    return build_h_ling_rankings(model_name="gpt2-small", nlp_islands_dir=get_nlp_islands_dir(PROJECT_ROOT))


def run(
    heads_json: Path | None = None,
    ranking_key: str = "combined",
    head_set_name: str = "H_causal",
    n_random_trials: int = 30,
    batch_size: int = 32,
    seed: int = SEED,
    device: str | None = None,
) -> dict:
    data_dir = get_data_dir(PROJECT_ROOT)
    out_dir = get_results_dir("stage3_1_topk", PROJECT_ROOT)
    quads = load_quadruples_jsonl(data_dir / "adjunct_quadruples_test.jsonl")
    model = load_gpt2_small(device=device)

    # Single-set custom override mode
    if heads_json is not None:
        ranking_data = json.loads(heads_json.read_text(encoding="utf-8"))
        ranked_heads = [(int(l), int(h)) for l, h in ranking_data["ranked_heads"][ranking_key]]
        res = run_stage3_1_topk_patching(
            model=model,
            quads=quads,
            ranked_heads=ranked_heads,
            head_set_name=head_set_name,
            ks=DEFAULT_TOP_KS,
            n_random_trials=n_random_trials,
            batch_size=batch_size,
            seed=seed,
            show_progress=True,
        )
        (out_dir / f"topk_results_{head_set_name.lower()}.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8"
        )
        plot_stage3_1_topk(res, out_dir)
        return res

    # Primary head-to-head mode: H_causal vs Step 2B H_ling rankings
    hc_path = get_results_dir("stage2a_localization", PROJECT_ROOT) / "h_causal_ranking.json"
    hc_data = json.loads(hc_path.read_text(encoding="utf-8"))
    hl_data = _load_h_ling_data()

    def _to_tuples(lst: list[list[int]]) -> list[tuple[int, int]]:
        return [(int(l), int(h)) for l, h in lst]

    head_rankings: dict[str, list[tuple[int, int]]] = {
        "H_causal": _to_tuples(hc_data["ranked_heads"]["combined"]),
        "H_ling_fa_t": _to_tuples(hl_data["ranked_heads"]["fa_t"]),
        "H_ling_fa_diff": _to_tuples(hl_data["ranked_heads"]["fa_diff"]),
        "H_ling_fa_bad_gt_good": _to_tuples(hl_data["ranked_heads"]["fa_bad_gt_good_t"]),
        "H_ling_shared_all3": _to_tuples(hl_data["ranked_heads"]["shared_all3_t"]),
        "H_ling_cnp_t": _to_tuples(hl_data["ranked_heads"]["cnp_t"]),
        "H_ling_wh_t": _to_tuples(hl_data["ranked_heads"]["wh_t"]),
    }
    if "quad_final_t" in hl_data["ranked_heads"]:
        head_rankings["H_ling_quad_decl"] = _to_tuples(hl_data["ranked_heads"]["quad_final_t"])

    full_sig_sets: dict[str, list[tuple[int, int]]] = {
        "H_ling_fa_sig_all": _to_tuples(hl_data["significant_sets"]["fa_good_gt_bad"]),
        "H_ling_fa_bad_gt_good_all": _to_tuples(hl_data["significant_sets"]["fa_bad_gt_good"]),
        "H_ling_shared_all3_all": _to_tuples(hl_data["significant_sets"]["shared_all3"]),
    }

    res = run_stage3_1_head_to_head(
        model=model,
        quads=quads,
        head_rankings=head_rankings,
        full_significant_sets=full_sig_sets,
        layer_matched_all_k_sets=("H_causal", "H_ling_fa_t", "H_ling_shared_all3"),
        ks=DEFAULT_TOP_KS,
        primary_k=PRIMARY_K,
        n_random_trials=n_random_trials,
        batch_size=batch_size,
        seed=seed,
        show_progress=True,
    )

    # Save backward-compatible H_causal JSON + full comparison JSON
    (out_dir / "topk_results_h_causal.json").write_text(
        json.dumps(res["head_sets"]["H_causal"], indent=2), encoding="utf-8"
    )
    (out_dir / "topk_comparison_h_causal_vs_h_ling.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )

    plot_stage3_1_topk(res["head_sets"]["H_causal"], out_dir)
    plot_stage3_1_head_to_head(res, out_dir)

    print(f"[Stage 3.1 | Head-to-Head at k={PRIMARY_K} (all_positions)]")
    for sname, sdata in res["head_sets"].items():
        r10 = next(r for r in sdata["modes"]["all_positions"] if r["k"] == PRIMARY_K)
        blk = r10["target"]["blocking"]["norm_wh_lic"]
        rsc = r10["target"]["rescuing"]["norm_wh_lic"]
        p_b = r10["layer_matched_control"]["blocking_norm_wh"]["p_value"]
        p_r = r10["layer_matched_control"]["rescuing_norm_wh"]["p_value"]
        print(f"  {sname:22s} | Blocking={blk:+.3f} (p_lm={p_b:.3f}) | Rescuing={rsc:+.3f} (p_lm={p_r:.3f})")

    print("[Stage 3.1 | Full Holm-Significant Step 2B Sets (all_positions)]")
    for fs_name, fs_data in res["full_significant_sets"].items():
        m = fs_data["modes"]["all_positions"]
        blk = m["target"]["blocking"]["norm_wh_lic"]
        rsc = m["target"]["rescuing"]["norm_wh_lic"]
        rb = m["random_control"]["blocking_norm_wh"]["mean"]
        rr = m["random_control"]["rescuing_norm_wh"]["mean"]
        pb = m["random_control"]["blocking_norm_wh"]["p_value"]
        pr = m["random_control"]["rescuing_norm_wh"]["p_value"]
        print(
            f"  {fs_name:26s} (n={fs_data['n_heads']:2d}) | "
            f"Blocking={blk:+.3f} (rand={rb:+.3f}, p={pb:.3f}) | "
            f"Rescuing={rsc:+.3f} (rand={rr:+.3f}, p={pr:.3f})"
        )
    print(f"[Stage 3.1] Saved to {out_dir}")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3.1: Top-k Head-Output Patching (H_causal vs H_ling)")
    parser.add_argument("--heads-json", type=Path, default=None)
    parser.add_argument("--ranking-key", type=str, default="combined")
    parser.add_argument("--head-set-name", type=str, default="H_causal")
    parser.add_argument("--n-random-trials", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run(
        args.heads_json,
        args.ranking_key,
        args.head_set_name,
        args.n_random_trials,
        args.batch_size,
        args.seed,
        args.device,
    )
