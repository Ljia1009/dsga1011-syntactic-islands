"""Tests for Token-Aligned 2x2 Minimal Quadruples alignment and split disjointness."""

from __future__ import annotations

from src.config import (
    DECL_FINAL_SLOT_INDICES,
    DECL_SLOT_INDICES,
    EXPECTED_DECL_FINAL_SEQ_LEN,
    EXPECTED_DECL_SEQ_LEN,
    EXPECTED_SEQ_LEN,
    SLOT_INDICES,
)
from src.data.quadruples import (
    quadruples_to_declarative_tensors,
    quadruples_to_token_tensors,
    validate_quadruple_alignment,
)


def test_all_quadruples_strictly_aligned(model, small_quads):
    disc, test, _ = small_quads
    for q in disc + test:
        ok, msg = validate_quadruple_alignment(q, model.tokenizer)
        assert ok, f"Quad {q.quad_id} failed alignment: {msg}"


def test_tensor_shapes_and_prefix_equality(model, small_quads):
    disc, _, _ = small_quads
    bundle = quadruples_to_token_tensors(disc, model.tokenizer, device=model.cfg.device)
    for k in ("ni_pos", "ni_neg", "i_pos", "i_neg"):
        assert bundle[k].shape == (len(disc), EXPECTED_SEQ_LEN)

    # Positions 0..4 are identical between Non-Island and Island (matching +/-Wh)
    assert (bundle["ni_pos"][:, :5] == bundle["i_pos"][:, :5]).all()
    assert (bundle["ni_neg"][:, :5] == bundle["i_neg"][:, :5]).all()

    # Positions 6, 8, 9, 10, 11 are identical between Non-Island and Island
    for pos in (6, 8, 9, 10, 11):
        assert (bundle["ni_pos"][:, pos] == bundle["i_pos"][:, pos]).all()
        assert (bundle["ni_neg"][:, pos] == bundle["i_neg"][:, pos]).all()

    # Positions other than filler (3) are identical between +Wh and -Wh
    for pos in range(EXPECTED_SEQ_LEN):
        if pos == SLOT_INDICES["filler"]:
            assert not (bundle["ni_pos"][:, pos] == bundle["ni_neg"][:, pos]).any()
        else:
            assert (bundle["ni_pos"][:, pos] == bundle["ni_neg"][:, pos]).all()
            assert (bundle["i_pos"][:, pos] == bundle["i_neg"][:, pos]).all()


def test_discovery_and_test_splits_lexically_disjoint(small_quads):
    disc, test, _ = small_quads
    disc_names = {n for q in disc for n in (q.subj1, q.obj1, q.subj2)}
    test_names = {n for q in test for n in (q.subj1, q.obj1, q.subj2)}
    assert disc_names.isdisjoint(test_names), f"Shared names: {disc_names & test_names}"

    disc_ni = {q.ni_verb for q in disc}
    test_ni = {q.ni_verb for q in test}
    assert disc_ni.isdisjoint(test_ni)

    disc_isl = {q.isl_verb for q in disc}
    test_isl = {q.isl_verb for q in test}
    assert disc_isl.isdisjoint(test_isl)

    disc_gap = {q.gap_verb for q in disc}
    test_gap = {q.gap_verb for q in test}
    assert disc_gap.isdisjoint(test_gap)

    disc_pg = {q.post_gap for q in disc}
    test_pg = {q.post_gap for q in test}
    assert disc_pg.isdisjoint(test_pg)


def test_matched_declaratives_strictly_aligned(model, small_quads):
    disc, _, _ = small_quads
    dt = quadruples_to_declarative_tensors(disc, model.tokenizer, device=model.cfg.device)
    assert dt["decl_ni"].shape == (len(disc), EXPECTED_DECL_SEQ_LEN)
    assert dt["decl_i"].shape == (len(disc), EXPECTED_DECL_SEQ_LEN)
    assert dt["decl_final_ni"].shape == (len(disc), EXPECTED_DECL_FINAL_SEQ_LEN)
    assert dt["decl_final_i"].shape == (len(disc), EXPECTED_DECL_FINAL_SEQ_LEN)

    for pos in range(EXPECTED_DECL_SEQ_LEN):
        if pos not in (DECL_SLOT_INDICES["main_verb"], DECL_SLOT_INDICES["island_boundary"]):
            assert (dt["decl_ni"][:, pos] == dt["decl_i"][:, pos]).all()
    for pos in range(EXPECTED_DECL_FINAL_SEQ_LEN):
        if pos not in (DECL_FINAL_SLOT_INDICES["main_verb"], DECL_FINAL_SLOT_INDICES["island_boundary"]):
            assert (dt["decl_final_ni"][:, pos] == dt["decl_final_i"][:, pos]).all()
