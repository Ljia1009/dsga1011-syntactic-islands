"""Unit tests for Wh-Licensing, Gap-vs-Obj, SLOR, and batched padding invariance."""

from __future__ import annotations

import numpy as np
import torch

from src.config import EXPECTED_SEQ_LEN, SLOT_INDICES
from src.metrics import (
    compute_sentence_logprobs_and_slor,
    extract_quadruple_scores_from_logits,
)


def test_wh_licensing_and_island_effect_synthetic():
    n, seq, vocab = 3, EXPECTED_SEQ_LEN, 20
    pg_ids = torch.tensor([5, 6, 7])
    obj_id = 8
    punct_id = 9

    # Construct controlled logits so exact expected log-prob differences are known
    base = torch.zeros((n, seq, vocab))
    ni_pos = base.clone()
    ni_neg = base.clone()
    i_pos = base.clone()
    i_neg = base.clone()

    gp = SLOT_INDICES["gap_verb"]
    for b in range(n):
        ni_pos[b, gp, pg_ids[b]] = 3.0
        ni_neg[b, gp, pg_ids[b]] = 0.0
        i_pos[b, gp, pg_ids[b]] = 0.5
        i_neg[b, gp, pg_ids[b]] = 0.0
        ni_pos[b, gp, obj_id] = 0.0
        i_pos[b, gp, obj_id] = 2.0

    scores = extract_quadruple_scores_from_logits(
        ni_pos, ni_neg, i_pos, i_neg, pg_ids, obj_id, punct_id
    )
    assert np.all(scores["wh_lic_ni"] > scores["wh_lic_i"])
    assert np.all(scores["island_effect"] > 0.0)
    # Gap-vs-Obj identity: log P(pg) - log P(obj) == logit(pg) - logit(obj)
    assert np.allclose(scores["gvo_ni_pos"], 3.0, atol=1e-5)
    assert np.allclose(scores["gvo_i_pos"], -1.5, atol=1e-5)


def test_batched_slor_matches_unbatched(model):
    sentences = [
        "The cat sat.",
        "I know who Derek told Richard that Mary shocked yesterday.",
        "Who did John say that Mary saw in the park?",
        "Birds fly.",
    ]
    vocab_size = model.cfg.d_vocab
    unigram_lp = torch.full((vocab_size,), -float(np.log(vocab_size)), dtype=torch.float32)

    batched = compute_sentence_logprobs_and_slor(model, sentences, unigram_lp, batch_size=4)
    unbatched = compute_sentence_logprobs_and_slor(model, sentences, unigram_lp, batch_size=1)

    assert np.allclose(batched["total_logprob"], unbatched["total_logprob"], atol=1e-4)
    assert np.allclose(batched["slor"], unbatched["slor"], atol=1e-4)
    assert np.array_equal(batched["token_len"], unbatched["token_len"])


def test_step1_brown_word_slor_matches_saved_scores(model):
    """Verify our Brown word-level SLOR reproduces Step 1's saved gpt2-small SLOR to ~1e-3."""
    import pandas as pd
    from src.config import get_nlp_islands_dir
    from src.data.blimp_loader import load_step1_unigram_model

    nlp_dir = get_nlp_islands_dir()
    step1_csv = nlp_dir / "finite_adjunct_balanced_results" / "slor" / "scores_gpt2-small.csv"
    df = pd.read_csv(step1_csv).head(8)
    word_uni = load_step1_unigram_model(nlp_dir)

    res = compute_sentence_logprobs_and_slor(
        model,
        df["sentence"].tolist(),
        unigram_logprobs=None,
        batch_size=4,
        word_unigram=word_uni,
    )
    assert np.allclose(res["total_logprob"], df["lm_logprob"].to_numpy(), atol=5e-2)
    assert np.allclose(res["slor"], df["slor"].to_numpy(), atol=5e-3)
    assert np.array_equal(res["word_len"], df["word_count"].to_numpy())
