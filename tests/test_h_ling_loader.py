"""Unit tests for Step 1 / Step 2B loader (nlp_islands_attention) and hypergeometric overlap math."""

from __future__ import annotations

from src.analysis.head_comparison import hypergeom_overlap_stats
from src.config import BLIMP_PARADIGMS, get_nlp_islands_dir
from src.data.blimp_loader import load_blimp_paradigm
from src.data.h_ling_loader import (
    build_h_ling_rankings,
    load_step1_slor_summary,
    load_step2b_global_attention,
    load_step2b_head_table,
)


def test_step2b_h_ling_counts_and_rankings_gpt2_small():
    nlp_dir = get_nlp_islands_dir()
    df = load_step2b_head_table("gpt2-small", nlp_dir)
    assert len(df) == 144
    assert len(df[["layer", "head"]].drop_duplicates()) == 144

    rankings = build_h_ling_rankings("gpt2-small", nlp_dir)
    counts = rankings["significant_counts"]
    # Verify exact agreement with Step 2B head_counts.csv
    assert counts["fa_good_gt_bad"] == 67
    assert counts["fa_bad_gt_good"] == 52
    assert counts["cnp_good_gt_bad"] == 104
    assert counts["wh_good_gt_bad"] == 86
    assert counts["shared_fa_cnp"] == 53
    assert counts["shared_all3"] == 31

    for rname, heads in rankings["ranked_heads"].items():
        assert len(heads) == 144, f"{rname} has {len(heads)} heads"
        assert len({(l, h) for l, h in heads}) == 144


def test_step1_slor_and_local_paradigms_load():
    nlp_dir = get_nlp_islands_dir()
    slor = load_step1_slor_summary(nlp_dir)
    assert "finite_adjunct_balanced" in slor
    assert "complex_NP_island" in slor
    assert "wh_island" in slor

    g_attn = load_step2b_global_attention(nlp_dir)
    assert len(g_attn) == 9  # 3 datasets x 3 models

    fa_pairs = load_blimp_paradigm(BLIMP_PARADIGMS["finite_adjunct_balanced"], max_examples=5, nlp_islands_dir=nlp_dir)
    wh_pairs = load_blimp_paradigm(BLIMP_PARADIGMS["wh_island"], max_examples=5, nlp_islands_dir=nlp_dir)
    assert len(fa_pairs) == 5 and len(wh_pairs) == 5
    assert fa_pairs[0]["sentence_good"].endswith("?")
    assert wh_pairs[0]["sentence_good"].endswith("?")


def test_hypergeom_overlap_exact():
    a = {(0, i) for i in range(10)}
    b = {(0, i) for i in range(5, 15)}
    res = hypergeom_overlap_stats(a, b, total_heads=144)
    assert res["overlap"] == 5
    assert abs(res["expected"] - (100.0 / 144.0)) < 1e-9
    assert 0.0 < res["p_enrichment"] < 0.001
