"""Utilities for loading GPT-2 small via TransformerLens and managing device/batching."""

from __future__ import annotations

import os
from typing import Any, Sequence

import torch

from src.config import MODEL_NAME

# Avoid occasional hangs with hf-xet chunk reconstruction on macOS
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

TLModel = Any


def get_device(preferred: str | None = None) -> str:
    """Auto-detect the best available torch device."""
    if preferred is not None:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_gpt2_small(device: str | None = None) -> TLModel:
    """Load gpt2-small via TransformerLens (supports v4 TransformerBridge and v2/v3 HookedTransformer)."""
    dev = get_device(device)
    torch.set_grad_enabled(False)
    try:
        from transformer_lens import TransformerBridge

        model = TransformerBridge.boot_transformers(MODEL_NAME, device=dev)
        model.enable_compatibility_mode()
    except ImportError:
        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained(MODEL_NAME, device=dev)
    model.eval()
    return model


def tokenize_padded_batch(
    model: TLModel,
    sentences: Sequence[str],
    prepend_bos: bool = True,
) -> tuple[torch.Tensor, list[int]]:
    """Tokenize variable-length sentences into a right-padded batch tensor.

    Because GPT-2 uses causal attention and absolute positional embeddings,
    right-padding tokens never affect logits at earlier real token positions.

    Returns:
        tokens: LongTensor of shape [batch, max_len] on model.cfg.device.
        lengths: True token length (including BOS if prepend_bos=True) per sentence.
    """
    tok_lists: list[list[int]] = []
    lengths: list[int] = []
    for sent in sentences:
        t = model.to_tokens(sent, prepend_bos=prepend_bos)[0].tolist()
        tok_lists.append(t)
        lengths.append(len(t))

    max_len = max(lengths)
    pad_id = model.tokenizer.eos_token_id
    padded = [t + [pad_id] * (max_len - len(t)) for t in tok_lists]
    tokens = torch.tensor(padded, dtype=torch.long, device=model.cfg.device)
    return tokens, lengths
