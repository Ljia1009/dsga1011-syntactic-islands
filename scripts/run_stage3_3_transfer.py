"""Stage 3.3 Runner: Cross-Island Transfer via Mean Ablation on Step 1 & BLiMP Benchmarks (H_causal vs. H_ling)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BLIMP_PARADIGMS, PRIMARY_K, SEED, get_data_dir, get_nlp_islands_dir, get_results_dir
from src.data.blimp_loader import (
    get_or_build_gpt2_unigram_logprobs,
    load_blimp_paradigm,
    load_neutral_reference_sentences,
    load_step1_unigram_model,
)
from src.data.h_ling_loader import build_h_ling_rankings
from src.model_utils import load_gpt2_small
from src.patching.mean_ablation import compute_head_means, run_stage3_3_cross_island_transfer
from src.plotting import plot_stage3_3_transfer


def _load_h_ling_data() -> dict:
    comp_path = get_results_dir("stage2_comparison", PROJECT_ROOT) / "h_ling_ranking.json"
    if comp_path.is_file():
        return json.loads(comp_path.read_text(encoding="utf-8"))
    return build_h_ling_rankings(model_name="gpt2-small", nlp_islands_dir=get_nlp_islands_dir(PROJECT_ROOT))


def run(
    max_examples: int | None = None,
    n_random_primary: int = 30,
    n_random_other: int = 15,
    batch_size: int = 64,
    seed: int = SEED,
    device: str | None = None,
) -> dict:
    data_dir = get_data_dir(PROJECT_ROOT)
    nlp_dir = get_nlp_islands_dir(PROJECT_ROOT)
    out_dir = get_results_dir("stage3_3_transfer", PROJECT_ROOT)
    ranking_path = get_results_dir("stage2a_localization", PROJECT_ROOT) / "h_causal_ranking.json"
    ranking_data = json.loads(ranking_path.read_text(encoding="utf-8"))
    hl_data = _load_h_ling_data()

    ranked_heads_dict = {
        k: [(int(l), int(h)) for l, h in v]
        for k, v in ranking_data["ranked_heads"].items()
        if k in ("combined", "blocking", "rescuing")
    }

    h_ling_rankings_dict = {
        "h_ling_fa_t": [(int(l), int(h)) for l, h in hl_data["ranked_heads"]["fa_t"]],
        "h_ling_fa_diff": [(int(l), int(h)) for l, h in hl_data["ranked_heads"]["fa_diff"]],
        "h_ling_shared_all3": [(int(l), int(h)) for l, h in hl_data["ranked_heads"]["shared_all3_t"]],
        "h_ling_cnp_t": [(int(l), int(h)) for l, h in hl_data["ranked_heads"]["cnp_t"]],
        "h_ling_wh_t": [(int(l), int(h)) for l, h in hl_data["ranked_heads"]["wh_t"]],
        "h_ling_fa_bad_gt_good": [(int(l), int(h)) for l, h in hl_data["ranked_heads"]["fa_bad_gt_good_t"]],
    }
    if "quad_final_t" in hl_data["ranked_heads"]:
        h_ling_rankings_dict["h_ling_quad_decl"] = [
            (int(l), int(h)) for l, h in hl_data["ranked_heads"]["quad_final_t"]
        ]

    full_significant_sets = {
        "h_ling_fa_sig_all": [(int(l), int(h)) for l, h in hl_data["significant_sets"]["fa_good_gt_bad"]],
        "h_ling_shared_all3_all": [(int(l), int(h)) for l, h in hl_data["significant_sets"]["shared_all3"]],
    }

    model = load_gpt2_small(device=device)
    word_unigram = load_step1_unigram_model(nlp_islands_dir=nlp_dir)
    unigram_lp = get_or_build_gpt2_unigram_logprobs(
        model.tokenizer, data_dir / "gpt2_unigram_logprobs.pt"
    )

    blimp_datasets = {
        label: load_blimp_paradigm(cfg_name, max_examples=max_examples, nlp_islands_dir=nlp_dir)
        for label, cfg_name in BLIMP_PARADIGMS.items()
    }

    # Neutral WikiText-2 reference means (primary) + BLiMP-computed means (sensitivity check)
    ref_sents = load_neutral_reference_sentences(model.tokenizer, n_sentences=200, seed=seed)
    head_means_wiki = compute_head_means(model, ref_sents, batch_size=batch_size)

    blimp_ref_sents = []
    for pairs in blimp_datasets.values():
        blimp_ref_sents.extend([p["sentence_good"] for p in pairs[:60]])
    head_means_blimp = compute_head_means(model, blimp_ref_sents, batch_size=batch_size)

    res = run_stage3_3_cross_island_transfer(
        model=model,
        blimp_datasets=blimp_datasets,
        unigram_logprobs=unigram_lp,
        head_means=head_means_wiki,
        ranked_heads_dict=ranked_heads_dict,
        h_ling_rankings_dict=h_ling_rankings_dict,
        full_significant_sets=full_significant_sets,
        ks=(5, 10, 15, 20),
        n_random_primary=n_random_primary,
        n_random_other=n_random_other,
        batch_size=batch_size,
        seed=seed,
        alt_head_means=head_means_blimp,
        word_unigram=word_unigram,
        show_progress=True,
    )

    (out_dir / "cross_island_transfer.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot_stage3_3_transfer(res, out_dir)

    for p_label, p_res in res["paradigms"].items():
        base = p_res["baseline"]
        r10 = next(r for r in p_res["ablations_by_k"] if r["k"] == PRIMARY_K)
        hc = r10["h_causal"]
        lm = r10["layer_matched_control"]
        hl_fa = r10.get("h_ling_ablations", {}).get("h_ling_fa_t")
        hl_s3 = r10.get("h_ling_ablations", {}).get("h_ling_shared_all3")
        print(
            f"[Stage 3.3 | {p_label}] "
            f"Base: acc_slor={base['acc_slor']*100:.1f}%, ΔSLOR={base['delta_slor']['mean']:+.4f} | "
            f"H_causal(10): Δacc={hc['drop_acc_slor']*100:+.1f}%, Δ(ΔSLOR)={hc['drop_delta_slor']:+.4f} "
            f"(lm_rand={lm['drop_delta_slor']['mean']:+.4f}, p={lm['drop_delta_slor']['p_value_more_disruptive']:.3f})"
        )
        if hl_fa and hl_s3:
            print(
                f"           H_ling_FA(10): Δacc={hl_fa['drop_acc_slor']*100:+.1f}%, "
                f"Δ(ΔSLOR)={hl_fa['drop_delta_slor']:+.4f} (p_rand={hl_fa['vs_random']['drop_delta_slor']['p_value_more_disruptive']:.3f}) | "
                f"H_ling_All3(10): Δacc={hl_s3['drop_acc_slor']*100:+.1f}%, "
                f"Δ(ΔSLOR)={hl_s3['drop_delta_slor']:+.4f} (p_rand={hl_s3['vs_random']['drop_delta_slor']['p_value_more_disruptive']:.3f})"
            )
    print(f"[Stage 3.3] Saved to {out_dir}")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3.3: Step 1 & BLiMP Cross-Island Mean Ablation")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--n-random-primary", type=int, default=30)
    parser.add_argument("--n-random-other", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run(
        args.max_examples,
        args.n_random_primary,
        args.n_random_other,
        args.batch_size,
        args.seed,
        args.device,
    )
