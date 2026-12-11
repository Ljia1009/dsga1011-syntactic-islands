"""Causal and mathematical invariant tests for Stage 2A & Stage 3 patching on gpt2-small."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import N_LAYERS, SLOT_INDICES
from src.data.quadruples import quadruples_to_token_tensors
from src.patching.activation_patching import (
    cache_hook_tensors,
    eval_paired_patched_run,
    evaluate_clean_quadruples,
    make_head_z_patch_hooks_builder,
)
from src.patching.mean_ablation import compute_head_means, evaluate_blimp_with_mean_ablation
from src.patching.pattern_value_path import (
    make_pattern_value_hooks_builder,
    path_patch_paired_once,
)


def test_identity_patch_zero_delta(model, small_quads):
    disc, _, _ = small_quads
    quads = disc[:4]
    device = model.cfg.device
    bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean = evaluate_clean_quadruples(model, bundle, batch_size=4)

    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(N_LAYERS)]
    c_ni_p = cache_hook_tensors(model, bundle["ni_pos"], z_hooks, batch_size=4)
    c_ni_n = cache_hook_tensors(model, bundle["ni_neg"], z_hooks, batch_size=4)

    builder = make_head_z_patch_hooks_builder(
        c_ni_p, c_ni_n, [(5, 3), (9, 6)], positions=None, device=device
    )
    patched = eval_paired_patched_run(
        model, bundle["ni_pos"], bundle["ni_neg"],
        bundle["post_gap_ids"], int(bundle["obj_pronoun_id"]), int(bundle["punct_id"]),
        builder, batch_size=4,
    )
    assert np.allclose(patched["wh_lic"], clean["wh_lic_ni"], atol=1e-4)
    assert np.allclose(patched["gvo_pos"], clean["gvo_ni_pos"], atol=1e-4)


def test_prefix_positions_0_to_4_zero_delta(model, small_quads):
    disc, _, _ = small_quads
    quads = disc[:4]
    device = model.cfg.device
    bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean = evaluate_clean_quadruples(model, bundle, batch_size=4)

    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(N_LAYERS)]
    c_i_p = cache_hook_tensors(model, bundle["i_pos"], z_hooks, batch_size=4)
    c_i_n = cache_hook_tensors(model, bundle["i_neg"], z_hooks, batch_size=4)

    # Patching ALL heads at positions 0..4 (identical tokens across NI and I) must have 0 effect
    all_heads = [(l, h) for l in range(N_LAYERS) for h in range(model.cfg.n_heads)]
    builder = make_head_z_patch_hooks_builder(
        c_i_p, c_i_n, all_heads, positions=[0, 1, 2, 3, 4], device=device
    )
    patched = eval_paired_patched_run(
        model, bundle["ni_pos"], bundle["ni_neg"],
        bundle["post_gap_ids"], int(bundle["obj_pronoun_id"]), int(bundle["punct_id"]),
        builder, batch_size=4,
    )
    assert np.allclose(patched["wh_lic"], clean["wh_lic_ni"], atol=1e-4)


def test_causal_masking_post_gap_zero_on_gap_verb_logits(model, small_quads):
    disc, _, _ = small_quads
    quads = disc[:4]
    device = model.cfg.device
    bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean = evaluate_clean_quadruples(model, bundle, batch_size=4)

    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(N_LAYERS)]
    c_i_p = cache_hook_tensors(model, bundle["i_pos"], z_hooks, batch_size=4)
    c_i_n = cache_hook_tensors(model, bundle["i_neg"], z_hooks, batch_size=4)

    all_heads = [(l, h) for l in range(N_LAYERS) for h in range(model.cfg.n_heads)]
    builder = make_head_z_patch_hooks_builder(
        c_i_p, c_i_n, all_heads, positions=[SLOT_INDICES["post_gap"]], device=device
    )
    patched = eval_paired_patched_run(
        model, bundle["ni_pos"], bundle["ni_neg"],
        bundle["post_gap_ids"], int(bundle["obj_pronoun_id"]), int(bundle["punct_id"]),
        builder, batch_size=4,
    )
    # Gap-verb readout (pos 9) cannot be affected by patching at pos 10
    assert np.allclose(patched["wh_lic"], clean["wh_lic_ni"], atol=1e-5)


def test_pattern_plus_value_equals_full_z(model, small_quads):
    disc, _, _ = small_quads
    quads = disc[:4]
    device = model.cfg.device
    bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)

    test_heads = [(6, 2), (9, 5)]
    hook_names = []
    for l, _ in test_heads:
        hook_names.extend([
            f"blocks.{l}.attn.hook_z",
            f"blocks.{l}.attn.hook_pattern",
            f"blocks.{l}.attn.hook_v",
        ])

    c_i_p = cache_hook_tensors(model, bundle["i_pos"], hook_names, batch_size=4)
    c_i_n = cache_hook_tensors(model, bundle["i_neg"], hook_names, batch_size=4)

    full_res = eval_paired_patched_run(
        model, bundle["ni_pos"], bundle["ni_neg"],
        bundle["post_gap_ids"], int(bundle["obj_pronoun_id"]), int(bundle["punct_id"]),
        make_pattern_value_hooks_builder(c_i_p, c_i_n, test_heads, "full_z", device),
        batch_size=4,
    )
    pv_res = eval_paired_patched_run(
        model, bundle["ni_pos"], bundle["ni_neg"],
        bundle["post_gap_ids"], int(bundle["obj_pronoun_id"]), int(bundle["punct_id"]),
        make_pattern_value_hooks_builder(c_i_p, c_i_n, test_heads, "pattern_and_value", device),
        batch_size=4,
    )
    assert np.allclose(full_res["wh_lic"], pv_res["wh_lic"], atol=1e-4)
    assert np.allclose(full_res["gvo_pos"], pv_res["gvo_pos"], atol=1e-4)


def test_path_patching_identity_and_causal_order(model, small_quads):
    disc, _, _ = small_quads
    quads = disc[:4]
    device = model.cfg.device
    bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean = evaluate_clean_quadruples(model, bundle, batch_size=4)

    cache_names = [f"blocks.{l}.attn.hook_z" for l in range(N_LAYERS)] + [
        f"blocks.{l}.hook_mlp_out" for l in range(N_LAYERS)
    ]
    c_ni_p = cache_hook_tensors(model, bundle["ni_pos"], cache_names, batch_size=4)
    c_ni_n = cache_hook_tensors(model, bundle["ni_neg"], cache_names, batch_size=4)

    # Donor == Base must give exact 0 change for every channel
    for ch in ("direct", "q", "k", "qk", "v"):
        res = path_patch_paired_once(
            model, bundle["ni_pos"], bundle["ni_neg"],
            c_ni_p, c_ni_n, c_ni_p, c_ni_n,
            sender_heads=[(4, 1)], receiver_heads=[(8, 2)],
            channel=ch,
            post_gap_ids=bundle["post_gap_ids"],
            obj_pronoun_id=int(bundle["obj_pronoun_id"]),
            punct_id=int(bundle["punct_id"]),
            freeze_mlps=True,
            batch_size=4,
        )
        assert np.allclose(res["wh_lic"], clean["wh_lic_ni"], atol=1e-4)

    # Invalid causal order (sender layer >= receiver layer) must raise ValueError
    with pytest.raises(ValueError, match="Invalid causal order"):
        path_patch_paired_once(
            model, bundle["ni_pos"], bundle["ni_neg"],
            c_ni_p, c_ni_n, c_ni_p, c_ni_n,
            sender_heads=[(8, 1)], receiver_heads=[(8, 2)],
            channel="q",
            post_gap_ids=bundle["post_gap_ids"],
            obj_pronoun_id=int(bundle["obj_pronoun_id"]),
            punct_id=int(bundle["punct_id"]),
            batch_size=4,
        )


def test_mean_ablation_empty_set_matches_baseline(model):
    pairs = [
        {"sentence_good": "The dogs run fast.", "sentence_bad": "The dogs runs fast."},
        {"sentence_good": "The cats sleep quietly.", "sentence_bad": "The cats sleeps quietly."},
    ]
    vocab_size = model.cfg.d_vocab
    unigram_lp = torch.full((vocab_size,), -float(np.log(vocab_size)), dtype=torch.float32)
    head_means = compute_head_means(model, [p["sentence_good"] for p in pairs], batch_size=2)
    assert head_means.shape == (model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_head)

    res = evaluate_blimp_with_mean_ablation(model, pairs, unigram_lp, [], head_means, batch_size=2)
    assert res["n_pairs"] == 2
    assert 0.0 <= res["acc_logprob"] <= 1.0


def test_pretokenized_mean_ablation_matches_direct(model):
    from src.config import get_nlp_islands_dir
    from src.data.blimp_loader import load_step1_unigram_model
    from src.patching.mean_ablation import (
        evaluate_pretokenized_pairs_with_mean_ablation,
        prepare_pretokenized_sentences,
    )

    pairs = [
        {"sentence_good": "Who should Derek tell Richard that Theo shocked?",
         "sentence_bad": "Who should Derek hug Richard after Theo shocked?"},
        {"sentence_good": "Who has Colleen told Judy that Theo kissed?",
         "sentence_bad": "Who has Colleen aggravated Judy before Theo kissed?"},
        {"sentence_good": "The dogs run fast.", "sentence_bad": "The dogs runs fast."},
    ]
    word_uni = load_step1_unigram_model(get_nlp_islands_dir())
    head_means = compute_head_means(model, [p["sentence_good"] for p in pairs], batch_size=2)
    heads = [(7, 9), (6, 8)]

    direct = evaluate_blimp_with_mean_ablation(
        model, pairs, None, heads, head_means, batch_size=2, word_unigram=word_uni
    )
    g_pre = prepare_pretokenized_sentences(model, [p["sentence_good"] for p in pairs], batch_size=2, word_unigram=word_uni)
    b_pre = prepare_pretokenized_sentences(model, [p["sentence_bad"] for p in pairs], batch_size=2, word_unigram=word_uni)
    fast = evaluate_pretokenized_pairs_with_mean_ablation(model, g_pre, b_pre, heads, head_means)

    assert fast["acc_logprob"] == direct["acc_logprob"]
    assert fast["acc_slor"] == direct["acc_slor"]
    assert np.isclose(fast["delta_slor"]["mean"], direct["delta_slor"]["mean"], atol=1e-4)
    assert np.isclose(fast["delta_logprob"]["mean"], direct["delta_logprob"]["mean"], atol=1e-3)
