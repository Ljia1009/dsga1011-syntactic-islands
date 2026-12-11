"""Stage 3.2 Runner: Pattern vs. Value Patching, Attention Profiling & Q/K/V Path Patching (H_causal & H_ling)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PRIMARY_K, get_data_dir, get_nlp_islands_dir, get_results_dir
from src.data.h_ling_loader import build_h_ling_rankings, load_step2b_head_table
from src.data.quadruples import load_quadruples_jsonl
from src.model_utils import load_gpt2_small
from src.patching.pattern_value_path import (
    run_pattern_vs_value_patching,
    run_stage3_2_path_patching,
)
from src.plotting import plot_stage3_2_mechanisms


def _load_h_ling_data() -> dict:
    comp_path = get_results_dir("stage2_comparison", PROJECT_ROOT) / "h_ling_ranking.json"
    if comp_path.is_file():
        return json.loads(comp_path.read_text(encoding="utf-8"))
    return build_h_ling_rankings(model_name="gpt2-small", nlp_islands_dir=get_nlp_islands_dir(PROJECT_ROOT))


def run(
    top_k: int = PRIMARY_K,
    n_senders: int = 5,
    n_receivers: int = 5,
    batch_size: int = 32,
    device: str | None = None,
) -> dict:
    data_dir = get_data_dir(PROJECT_ROOT)
    out_dir = get_results_dir("stage3_2_mechanisms", PROJECT_ROOT)
    ranking_path = get_results_dir("stage2a_localization", PROJECT_ROOT) / "h_causal_ranking.json"
    ranking_data = json.loads(ranking_path.read_text(encoding="utf-8"))
    hl_data = _load_h_ling_data()
    hl_table = load_step2b_head_table(model_name="gpt2-small", nlp_islands_dir=get_nlp_islands_dir(PROJECT_ROOT))
    hl_lookup = {(int(r.layer), int(r.head)): r for r in hl_table.itertuples()}

    top_heads = [(int(l), int(h)) for l, h in ranking_data["ranked_heads"]["combined"][:top_k]]
    early_senders = [(int(l), int(h)) for l, h in ranking_data["ranked_heads"]["early_boundary_senders"][:n_senders]]
    late_receivers = [(int(l), int(h)) for l, h in ranking_data["ranked_heads"]["late_gap_receivers"][:n_receivers]]

    quads = load_quadruples_jsonl(data_dir / "adjunct_quadruples_test.jsonl")
    model = load_gpt2_small(device=device)

    # 1. Primary Pattern vs Value on Top-k H_causal
    pv_res = run_pattern_vs_value_patching(model, quads, top_heads, batch_size=batch_size)

    # Annotate each H_causal head with its Step 2B H_ling profile
    for entry in pv_res["per_head"]:
        key = (int(entry["layer"]), int(entry["head"]))
        hr = hl_lookup[key]
        entry["step2b_h_ling"] = {
            "fa_mean_diff": float(hr.fa_mean_diff),
            "fa_t": float(hr.fa_t),
            "fa_sig_good_gt_bad": bool(hr.fa_sig_good_gt_bad),
            "fa_sig_bad_gt_good": bool(hr.fa_sig_bad_gt_good),
            "cnp_t": float(hr.cnp_t),
            "cnp_sig_good_gt_bad": bool(hr.cnp_sig_good_gt_bad),
            "wh_t": float(hr.wh_t),
            "wh_sig_good_gt_bad": bool(hr.wh_sig_good_gt_bad),
            "sig_all3": bool(hr.sig_all3),
        }

    # 2. Pattern vs Value comparison on Top-k Step 2B H_ling rankings
    h_ling_pv_comparisons: dict[str, dict] = {}
    for hl_name, hl_key in [
        ("H_ling_fa_t", "fa_t"),
        ("H_ling_fa_diff", "fa_diff"),
        ("H_ling_shared_all3", "shared_all3_t"),
        ("H_ling_cnp_t", "cnp_t"),
    ]:
        hl_top = [(int(l), int(h)) for l, h in hl_data["ranked_heads"][hl_key][:top_k]]
        sub_pv = run_pattern_vs_value_patching(model, quads, hl_top, batch_size=batch_size)
        h_ling_pv_comparisons[hl_name] = {
            "top_heads": sub_pv["top_heads"],
            "joint": sub_pv["joint"],
            "per_head": sub_pv["per_head"],
            "attention_profiles": sub_pv["attention_profiles"],
        }
    pv_res["h_ling_comparisons"] = h_ling_pv_comparisons

    # 3. Primary Path Patching: Early H_causal Senders -> Late H_causal Receivers
    path_res = run_stage3_2_path_patching(
        model, quads, early_senders, late_receivers, batch_size=batch_size, show_progress=True
    )

    # 4. Comparison Path Patching: Early Step 2B H_ling Senders (layers <= min_receiver-1) -> Late H_causal Receivers
    min_rec_layer = min(l for l, _ in late_receivers)
    h_ling_path_comparisons: dict[str, dict] = {}
    for hl_name, hl_key in [("H_ling_fa_t_early", "fa_t"), ("H_ling_fa_diff_early", "fa_diff")]:
        hl_early = [
            (int(l), int(h))
            for l, h in hl_data["ranked_heads"][hl_key]
            if int(l) < min_rec_layer
        ][:n_senders]
        hl_path = run_stage3_2_path_patching(
            model, quads, hl_early, late_receivers, batch_size=batch_size, show_progress=False
        )
        h_ling_path_comparisons[hl_name] = {
            "early_senders": hl_path["early_senders"],
            "late_receivers": hl_path["late_receivers"],
            "group_results": hl_path["group_results"],
        }
    path_res["h_ling_sender_comparisons"] = h_ling_path_comparisons

    # Save JSON-serializable summaries & numpy tensors separately
    pv_json = {k: v for k, v in pv_res.items() if k != "mean_attention_maps"}
    (out_dir / "pattern_vs_value.json").write_text(json.dumps(pv_json, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "mean_attention_maps.npz", **pv_res["mean_attention_maps"])

    pw_serial = {
        d: {ch: mat.tolist() for ch, mat in mats.items()}
        for d, mats in path_res["pairwise_matrices"].items()
    }
    path_json = {
        "early_senders": path_res["early_senders"],
        "late_receivers": path_res["late_receivers"],
        "group_results": path_res["group_results"],
        "pairwise_matrices": pw_serial,
        "h_ling_sender_comparisons": h_ling_path_comparisons,
    }
    (out_dir / "path_patching.json").write_text(json.dumps(path_json, indent=2), encoding="utf-8")

    plot_stage3_2_mechanisms(pv_res, path_res, out_dir)

    j = pv_res["joint"]
    print(
        f"[Stage 3.2A | Joint Top-{top_k} H_causal] "
        f"Blocking: full_z={j['full_z']['blocking']['norm_wh_lic']:+.3f}, "
        f"pattern={j['pattern_only']['blocking']['norm_wh_lic']:+.3f}, "
        f"value={j['value_only']['blocking']['norm_wh_lic']:+.3f} | "
        f"Rescuing: full_z={j['full_z']['rescuing']['norm_wh_lic']:+.3f}, "
        f"pattern={j['pattern_only']['rescuing']['norm_wh_lic']:+.3f}, "
        f"value={j['value_only']['rescuing']['norm_wh_lic']:+.3f}"
    )
    for hl_name, hl_pv in h_ling_pv_comparisons.items():
        hj = hl_pv["joint"]
        print(
            f"[Stage 3.2A | Joint Top-{top_k} {hl_name:18s}] "
            f"Blocking: full_z={hj['full_z']['blocking']['norm_wh_lic']:+.3f}, "
            f"pattern={hj['pattern_only']['blocking']['norm_wh_lic']:+.3f}, "
            f"value={hj['value_only']['blocking']['norm_wh_lic']:+.3f} | "
            f"Rescuing: full_z={hj['full_z']['rescuing']['norm_wh_lic']:+.3f}, "
            f"pattern={hj['pattern_only']['rescuing']['norm_wh_lic']:+.3f}, "
            f"value={hj['value_only']['rescuing']['norm_wh_lic']:+.3f}"
        )
    grp = path_res["group_results"]["freeze_mlps_false"]
    print(
        "[Stage 3.2B | Group Path Patching (Early H_causal → Late Receivers)] "
        + " | ".join(
            f"{ch}: blk={grp[ch]['blocking']['norm_wh_lic']:+.3f}, rsc={grp[ch]['rescuing']['norm_wh_lic']:+.3f}"
            for ch in ("direct", "q", "k", "qk", "v")
        )
    )
    for hl_name, hlp in h_ling_path_comparisons.items():
        g2 = hlp["group_results"]["freeze_mlps_false"]
        print(
            f"[Stage 3.2B | Group Path Patching ({hl_name} → Late Receivers)] "
            + " | ".join(
                f"{ch}: blk={g2[ch]['blocking']['norm_wh_lic']:+.3f}, rsc={g2[ch]['rescuing']['norm_wh_lic']:+.3f}"
                for ch in ("direct", "q", "k", "qk", "v")
            )
        )
    print(f"[Stage 3.2] Saved to {out_dir}")
    return {"pattern_vs_value": pv_json, "path_patching": path_json}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3.2: Pattern vs Value & Path Patching")
    parser.add_argument("--top-k", type=int, default=PRIMARY_K)
    parser.add_argument("--n-senders", type=int, default=5)
    parser.add_argument("--n-receivers", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run(args.top_k, args.n_senders, args.n_receivers, args.batch_size, args.device)
