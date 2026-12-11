"""Stage 3.2: Attention-Pattern vs. Value Patching, Attention Profiling, and 3-Step Q/K/V Path Patching."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import torch
from tqdm import tqdm

from src.config import SLOT_INDICES
from src.data.quadruples import AdjunctQuadruple, quadruples_to_token_tensors
from src.metrics import extract_single_condition_scores
from src.model_utils import TLModel
from src.patching.activation_patching import (
    _summarize_patch_effect,
    cache_hook_tensors,
    eval_paired_patched_run,
    evaluate_clean_quadruples,
)


def make_pattern_value_hooks_builder(
    donor_pos_cache: dict[str, torch.Tensor],
    donor_neg_cache: dict[str, torch.Tensor],
    heads: Sequence[tuple[int, int]],
    mode: str,
    device: str | torch.device = "cpu",
) -> Callable[[int, int], list[tuple[str, Callable]]]:
    """Build hooks for full_z, pattern_only, value_only, or pattern_and_value patching."""
    if mode not in ("full_z", "pattern_only", "value_only", "pattern_and_value"):
        raise ValueError(f"Invalid mode: {mode}")

    by_layer: dict[int, list[int]] = {}
    for l, h in heads:
        by_layer.setdefault(int(l), []).append(int(h))

    def _builder(start: int, end: int) -> list[tuple[str, Callable]]:
        hooks: list[tuple[str, Callable]] = []
        for layer, head_list in by_layer.items():
            if mode == "full_z":
                hname = f"blocks.{layer}.attn.hook_z"
                donor_2b = torch.cat(
                    [donor_pos_cache[hname][start:end], donor_neg_cache[hname][start:end]], dim=0
                ).to(device)

                def _hz(act: torch.Tensor, hook: Any, _d: torch.Tensor = donor_2b, _hl: list[int] = head_list) -> torch.Tensor:
                    out = act.clone()
                    out[:, :, _hl, :] = _d[:, :, _hl, :]
                    return out

                hooks.append((hname, _hz))

            if mode in ("pattern_only", "pattern_and_value"):
                hname = f"blocks.{layer}.attn.hook_pattern"
                donor_2b = torch.cat(
                    [donor_pos_cache[hname][start:end], donor_neg_cache[hname][start:end]], dim=0
                ).to(device)

                def _hp(act: torch.Tensor, hook: Any, _d: torch.Tensor = donor_2b, _hl: list[int] = head_list) -> torch.Tensor:
                    out = act.clone()
                    out[:, _hl, :, :] = _d[:, _hl, :, :]
                    return out

                hooks.append((hname, _hp))

            if mode in ("value_only", "pattern_and_value"):
                hname = f"blocks.{layer}.attn.hook_v"
                donor_2b = torch.cat(
                    [donor_pos_cache[hname][start:end], donor_neg_cache[hname][start:end]], dim=0
                ).to(device)

                def _hv(act: torch.Tensor, hook: Any, _d: torch.Tensor = donor_2b, _hl: list[int] = head_list) -> torch.Tensor:
                    out = act.clone()
                    out[:, :, _hl, :] = _d[:, :, _hl, :]
                    return out

                hooks.append((hname, _hv))
        return hooks

    return _builder


def run_pattern_vs_value_patching(
    model: TLModel,
    quads: Sequence[AdjunctQuadruple],
    top_heads: Sequence[tuple[int, int]],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compare full_z vs pattern_only vs value_only patching (jointly & per head)."""
    device = model.cfg.device
    token_bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean_scores = evaluate_clean_quadruples(model, token_bundle, batch_size=batch_size)

    needed_layers = sorted({int(l) for l, _ in top_heads})
    hook_names = []
    for l in needed_layers:
        hook_names.extend([
            f"blocks.{l}.attn.hook_z",
            f"blocks.{l}.attn.hook_pattern",
            f"blocks.{l}.attn.hook_v",
        ])

    cache_ni_pos = cache_hook_tensors(model, token_bundle["ni_pos"], hook_names, batch_size=batch_size)
    cache_ni_neg = cache_hook_tensors(model, token_bundle["ni_neg"], hook_names, batch_size=batch_size)
    cache_i_pos = cache_hook_tensors(model, token_bundle["i_pos"], hook_names, batch_size=batch_size)
    cache_i_neg = cache_hook_tensors(model, token_bundle["i_neg"], hook_names, batch_size=batch_size)

    modes = ("full_z", "pattern_only", "value_only")

    def _eval_modes(head_subset: Sequence[tuple[int, int]]) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for mode in modes:
            blk_builder = make_pattern_value_hooks_builder(
                cache_i_pos, cache_i_neg, head_subset, mode=mode, device=device
            )
            blk_raw = eval_paired_patched_run(
                model, token_bundle["ni_pos"], token_bundle["ni_neg"],
                token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
                int(token_bundle["punct_id"]), blk_builder, batch_size=batch_size,
            )
            rsc_builder = make_pattern_value_hooks_builder(
                cache_ni_pos, cache_ni_neg, head_subset, mode=mode, device=device
            )
            rsc_raw = eval_paired_patched_run(
                model, token_bundle["i_pos"], token_bundle["i_neg"],
                token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
                int(token_bundle["punct_id"]), rsc_builder, batch_size=batch_size,
            )
            out[mode] = {
                "blocking": _summarize_patch_effect(blk_raw, clean_scores, direction="blocking"),
                "rescuing": _summarize_patch_effect(rsc_raw, clean_scores, direction="rescuing"),
            }
        return out

    joint = _eval_modes(top_heads)
    per_head: list[dict[str, Any]] = []
    for l, h in top_heads:
        res = _eval_modes([(int(l), int(h))])
        per_head.append({
            "layer": int(l),
            "head": int(h),
            "head_id": f"L{int(l)}H{int(h)}",
            "modes": res,
        })

    # Extract mean attention profiles across all 4 conditions for top_heads
    attn_profiles: dict[str, Any] = {}
    edge_defs = {
        "gap_verb_to_filler": (SLOT_INDICES["gap_verb"], SLOT_INDICES["filler"]),
        "gap_verb_to_boundary": (SLOT_INDICES["gap_verb"], SLOT_INDICES["island_boundary"]),
        "gap_verb_to_main_verb": (SLOT_INDICES["gap_verb"], SLOT_INDICES["main_verb"]),
        "gap_verb_to_subj2": (SLOT_INDICES["gap_verb"], SLOT_INDICES["subj2"]),
        "gap_verb_to_bos": (SLOT_INDICES["gap_verb"], SLOT_INDICES["bos"]),
        "boundary_to_filler": (SLOT_INDICES["island_boundary"], SLOT_INDICES["filler"]),
        "boundary_to_main_verb": (SLOT_INDICES["island_boundary"], SLOT_INDICES["main_verb"]),
    }

    mean_maps: dict[str, np.ndarray] = {}
    for l, h in top_heads:
        hid = f"L{int(l)}H{int(h)}"
        hname = f"blocks.{int(l)}.attn.hook_pattern"
        p_ni_pos = cache_ni_pos[hname][:, int(h), :, :].mean(dim=0).numpy()
        p_ni_neg = cache_ni_neg[hname][:, int(h), :, :].mean(dim=0).numpy()
        p_i_pos = cache_i_pos[hname][:, int(h), :, :].mean(dim=0).numpy()
        p_i_neg = cache_i_neg[hname][:, int(h), :, :].mean(dim=0).numpy()

        mean_maps[f"{hid}_ni_pos"] = p_ni_pos
        mean_maps[f"{hid}_ni_neg"] = p_ni_neg
        mean_maps[f"{hid}_i_pos"] = p_i_pos
        mean_maps[f"{hid}_i_neg"] = p_i_neg

        edges: dict[str, dict[str, float]] = {}
        for ename, (q_pos, k_pos) in edge_defs.items():
            ni_p = float(p_ni_pos[q_pos, k_pos])
            i_p = float(p_i_pos[q_pos, k_pos])
            ni_n = float(p_ni_neg[q_pos, k_pos])
            i_n = float(p_i_neg[q_pos, k_pos])
            edges[ename] = {
                "ni_pos": ni_p,
                "i_pos": i_p,
                "diff_pos_ni_minus_i": ni_p - i_p,
                "ni_neg": ni_n,
                "i_neg": i_n,
                "dd_wh_island": (ni_p - ni_n) - (i_p - i_n),
            }
        attn_profiles[hid] = edges

    return {
        "top_heads": [[int(l), int(h)] for l, h in top_heads],
        "joint": joint,
        "per_head": per_head,
        "attention_profiles": attn_profiles,
        "mean_attention_maps": mean_maps,
    }


def path_patch_paired_once(
    model: TLModel,
    base_pos: torch.Tensor,
    base_neg: torch.Tensor,
    base_pos_cache: dict[str, torch.Tensor],
    base_neg_cache: dict[str, torch.Tensor],
    donor_pos_cache: dict[str, torch.Tensor],
    donor_neg_cache: dict[str, torch.Tensor],
    sender_heads: Sequence[tuple[int, int]],
    receiver_heads: Sequence[tuple[int, int]],
    channel: str,
    post_gap_ids: torch.Tensor,
    obj_pronoun_id: int,
    punct_id: int,
    freeze_mlps: bool = False,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """3-step Path Patching from `sender_heads` -> `receiver_heads` through `channel`.

    Supported channels:
      - "direct": Direct path from senders to logits (all other attention heads frozen to base).
      - "q": Path from senders to receivers' Query input (hook_q).
      - "k": Path from senders to receivers' Key input (hook_k).
      - "qk": Path from senders to receivers' Query & Key inputs (routing).
      - "v": Path from senders to receivers' Value input (content/value overwriting).
    """
    if channel not in ("direct", "q", "k", "qk", "v"):
        raise ValueError(f"Unknown path patching channel: {channel}")
    if not sender_heads:
        raise ValueError("sender_heads must be non-empty")

    sender_set = {(int(l), int(h)) for l, h in sender_heads}
    receiver_set = {(int(l), int(h)) for l, h in receiver_heads}

    if channel != "direct":
        if not receiver_set:
            raise ValueError("receiver_heads must be non-empty for Q/K/V path patching")
        max_sender_layer = max(l for l, _ in sender_set)
        min_receiver_layer = min(l for l, _ in receiver_set)
        if max_sender_layer >= min_receiver_layer:
            raise ValueError(
                f"Invalid causal order: max sender layer {max_sender_layer} >= min receiver layer {min_receiver_layer}"
            )

    device = model.cfg.device
    senders_by_layer: dict[int, list[int]] = {}
    for l, h in sender_set:
        senders_by_layer.setdefault(l, []).append(h)

    receivers_by_layer: dict[int, list[int]] = {}
    for l, h in receiver_set:
        receivers_by_layer.setdefault(l, []).append(h)

    channel_hooks: list[str] = []
    if channel in ("q", "qk"):
        channel_hooks.append("hook_q")
    if channel in ("k", "qk"):
        channel_hooks.append("hook_k")
    if channel == "v":
        channel_hooks.append("hook_v")

    n = base_pos.shape[0]
    acc: dict[str, list[np.ndarray]] = {}

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = end - start
            tokens_2b = torch.cat([base_pos[start:end], base_neg[start:end]], dim=0)

            # --- Step 2: Counterfactual sender-only forward pass ---
            cf_store: dict[str, torch.Tensor] = {}
            step2_hooks: list[tuple[str, Callable]] = []

            # Capture receiver Q/K/V before layer's hook_z freezes the receiver output
            for rl in sorted(receivers_by_layer.keys()):
                for h_suffix in channel_hooks:
                    cap_name = f"blocks.{rl}.attn.{h_suffix}"

                    def _capture(act: torch.Tensor, hook: Any, _name: str = cap_name) -> torch.Tensor:
                        cf_store[_name] = act.detach().clone()
                        return act

                    step2_hooks.append((cap_name, _capture))

            # Freeze all attention heads to base EXCEPT sender_heads (patched from donor)
            n_layers = int(model.cfg.n_layers)
            for l in range(n_layers):
                z_name = f"blocks.{l}.attn.hook_z"
                base_z = torch.cat(
                    [base_pos_cache[z_name][start:end], base_neg_cache[z_name][start:end]], dim=0
                ).to(device)
                if l in senders_by_layer:
                    donor_z = torch.cat(
                        [donor_pos_cache[z_name][start:end], donor_neg_cache[z_name][start:end]], dim=0
                    ).to(device)
                    s_heads = senders_by_layer[l]
                    patched_z = base_z.clone()
                    patched_z[:, :, s_heads, :] = donor_z[:, :, s_heads, :]
                else:
                    patched_z = base_z

                def _freeze_or_send(act: torch.Tensor, hook: Any, _pz: torch.Tensor = patched_z) -> torch.Tensor:
                    return _pz

                step2_hooks.append((z_name, _freeze_or_send))

                if freeze_mlps:
                    m_name = f"blocks.{l}.hook_mlp_out"
                    base_m = torch.cat(
                        [base_pos_cache[m_name][start:end], base_neg_cache[m_name][start:end]], dim=0
                    ).to(device)

                    def _freeze_mlp(act: torch.Tensor, hook: Any, _bm: torch.Tensor = base_m) -> torch.Tensor:
                        return _bm

                    step2_hooks.append((m_name, _freeze_mlp))

            cf_logits = model.run_with_hooks(tokens_2b, fwd_hooks=step2_hooks)

            if channel == "direct":
                final_logits = cf_logits
            else:
                # --- Step 3: Patch ONLY receiver(s)' Q/K/V input from Step 2 ---
                step3_hooks: list[tuple[str, Callable]] = []
                for rl, r_heads in sorted(receivers_by_layer.items()):
                    for h_suffix in channel_hooks:
                        rec_name = f"blocks.{rl}.attn.{h_suffix}"
                        cf_val = cf_store[rec_name]

                        def _patch_rec(
                            act: torch.Tensor,
                            hook: Any,
                            _cf: torch.Tensor = cf_val,
                            _rh: list[int] = r_heads,
                        ) -> torch.Tensor:
                            out = act.clone()
                            out[:, :, _rh, :] = _cf[:, :, _rh, :]
                            return out

                        step3_hooks.append((rec_name, _patch_rec))

                final_logits = model.run_with_hooks(tokens_2b, fwd_hooks=step3_hooks)

            scores = extract_single_condition_scores(
                logits_pos=final_logits[:b],
                logits_neg=final_logits[b:],
                post_gap_ids=post_gap_ids[start:end],
                obj_pronoun_id=obj_pronoun_id,
                punct_id=punct_id,
            )
            for k, v in scores.items():
                acc.setdefault(k, []).append(v)

    return {k: np.concatenate(v, axis=0) for k, v in acc.items()}


def run_stage3_2_path_patching(
    model: TLModel,
    quads: Sequence[AdjunctQuadruple],
    early_senders: Sequence[tuple[int, int]],
    late_receivers: Sequence[tuple[int, int]],
    batch_size: int = 32,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run group-level and pairwise Q/K/V path patching from early senders to late receivers."""
    device = model.cfg.device
    token_bundle = quadruples_to_token_tensors(quads, model.tokenizer, device=device)
    clean_scores = evaluate_clean_quadruples(model, token_bundle, batch_size=batch_size)

    n_layers = int(model.cfg.n_layers)
    cache_names = [f"blocks.{l}.attn.hook_z" for l in range(n_layers)] + [
        f"blocks.{l}.hook_mlp_out" for l in range(n_layers)
    ]
    c_ni_p = cache_hook_tensors(model, token_bundle["ni_pos"], cache_names, batch_size=batch_size)
    c_ni_n = cache_hook_tensors(model, token_bundle["ni_neg"], cache_names, batch_size=batch_size)
    c_i_p = cache_hook_tensors(model, token_bundle["i_pos"], cache_names, batch_size=batch_size)
    c_i_n = cache_hook_tensors(model, token_bundle["i_neg"], cache_names, batch_size=batch_size)

    senders = [(int(l), int(h)) for l, h in early_senders]
    receivers = [(int(l), int(h)) for l, h in late_receivers]

    def _run_dir(
        s_heads: Sequence[tuple[int, int]],
        r_heads: Sequence[tuple[int, int]],
        channel: str,
        direction: str,
        freeze_mlps: bool,
    ) -> dict[str, float]:
        if direction == "blocking":
            raw = path_patch_paired_once(
                model, token_bundle["ni_pos"], token_bundle["ni_neg"],
                c_ni_p, c_ni_n, c_i_p, c_i_n,
                s_heads, r_heads, channel,
                token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
                int(token_bundle["punct_id"]), freeze_mlps=freeze_mlps, batch_size=batch_size,
            )
        else:
            raw = path_patch_paired_once(
                model, token_bundle["i_pos"], token_bundle["i_neg"],
                c_i_p, c_i_n, c_ni_p, c_ni_n,
                s_heads, r_heads, channel,
                token_bundle["post_gap_ids"], int(token_bundle["obj_pronoun_id"]),
                int(token_bundle["punct_id"]), freeze_mlps=freeze_mlps, batch_size=batch_size,
            )
        return _summarize_patch_effect(raw, clean_scores, direction=direction)

    # 1. Group-level path patching (both freeze_mlps=False and freeze_mlps=True)
    group_results: dict[str, Any] = {}
    for freeze_mlps in (False, True):
        key = "freeze_mlps_true" if freeze_mlps else "freeze_mlps_false"
        group_results[key] = {}
        for ch in ("direct", "q", "k", "qk", "v"):
            group_results[key][ch] = {
                "blocking": _run_dir(senders, receivers, ch, "blocking", freeze_mlps),
                "rescuing": _run_dir(senders, receivers, ch, "rescuing", freeze_mlps),
            }

    # 2. Pairwise sender x receiver path patching (Q, K, V; freeze_mlps=False)
    n_s, n_r = len(senders), len(receivers)
    pairwise: dict[str, dict[str, np.ndarray]] = {
        direction: {
            ch: np.zeros((n_s, n_r), dtype=np.float64) for ch in ("q", "k", "v")
        }
        for direction in ("blocking", "rescuing")
    }
    pairs_list = [(si, ri) for si in range(n_s) for ri in range(n_r)]
    it = tqdm(pairs_list, desc="Stage 3.2 pairwise path patching") if show_progress else pairs_list
    for si, ri in it:
        s_h = senders[si]
        r_h = receivers[ri]
        if s_h[0] >= r_h[0]:
            continue
        for direction in ("blocking", "rescuing"):
            for ch in ("q", "k", "v"):
                res = _run_dir([s_h], [r_h], ch, direction, freeze_mlps=False)
                pairwise[direction][ch][si, ri] = res["norm_wh_lic"]

    return {
        "early_senders": [[l, h] for l, h in senders],
        "late_receivers": [[l, h] for l, h in receivers],
        "group_results": group_results,
        "pairwise_matrices": pairwise,
    }
