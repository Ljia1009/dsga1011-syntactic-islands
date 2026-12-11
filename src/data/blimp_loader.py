"""BLiMP / Step 1 dataset loading, Brown word-level & WikiText-2 unigram SLOR, and neutral references."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

from src.config import SEED, get_nlp_islands_dir

# Exact word regex from Step 1 (nlp_islands_attention/slor.py)
STEP1_WORD_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)


class BrownWordUnigram:
    """Exact Step 1 word-level add-alpha unigram model (mirrors nlp_islands_attention/slor.py)."""

    def __init__(self, counts: dict[str, int], alpha: float = 1.0) -> None:
        if not counts or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Need nonempty corpus counts and finite positive alpha")
        self.counts: Counter[str] = Counter({str(k): int(v) for k, v in counts.items()})
        self.alpha: float = float(alpha)
        self.total: int = int(sum(self.counts.values()))
        self.denominator: float = float(self.total) + self.alpha * (len(self.counts) + 1)

    @staticmethod
    def tokenize_words(text: str) -> list[str]:
        return STEP1_WORD_RE.findall(text.casefold())

    def sentence_logprob(self, sentence: str) -> tuple[float, int, int]:
        """Return (sum log P_uni(w_i), word_count, oov_count) in natural log."""
        ws = self.tokenize_words(sentence)
        if not ws:
            raise ValueError(f"Sentence has no words: {sentence!r}")
        lp = math.fsum(
            math.log((self.counts.get(w, 0) + self.alpha) / self.denominator) for w in ws
        )
        oov = sum(1 for w in ws if w not in self.counts)
        return lp, len(ws), oov

    @classmethod
    def from_json(cls, path: Path) -> "BrownWordUnigram":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(counts=data["counts"], alpha=float(data.get("alpha", 1.0)))


def load_step1_unigram_model(nlp_islands_dir: Path | None = None) -> BrownWordUnigram:
    """Load the exact Brown word-level unigram model saved by Step 1."""
    base = nlp_islands_dir or get_nlp_islands_dir()
    candidates = [
        base / "finite_adjunct_balanced_results" / "slor" / "unigram_counts.json",
        base / "results" / "unigram_counts.json",
        base / "complex_np_results" / "unigram_counts.json",
        base / "wh_island_results" / "slor" / "unigram_counts.json",
    ]
    for path in candidates:
        if path.is_file():
            return BrownWordUnigram.from_json(path)
    raise FileNotFoundError(f"Could not find Step 1 unigram_counts.json under {base}")


def load_local_jsonl_pairs(
    path: Path,
    max_examples: int | None = None,
) -> list[dict[str, str]]:
    """Load minimal-pair sentences from a local Step 1 JSONL or JSON-array file."""
    raw = path.read_text(encoding="utf-8-sig")
    if raw.lstrip().startswith("["):
        rows = json.loads(raw)
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]

    pairs: list[dict[str, str]] = []
    for i, row in enumerate(rows):
        if max_examples is not None and i >= max_examples:
            break
        pairs.append({
            "pair_id": str(row.get("pairID", i)),
            "sentence_good": str(row["sentence_good"]),
            "sentence_bad": str(row["sentence_bad"]),
            "linguistics_term": str(row.get("linguistics_term", "")),
            "UID": str(row.get("UID", path.stem)),
        })
    return pairs


def load_blimp_paradigm(
    config_name: str,
    max_examples: int | None = None,
    nlp_islands_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Load a minimal-pair paradigm either from local Step 1 files (`local:...`) or HF BLiMP."""
    if config_name.startswith("local:"):
        rel = config_name[len("local:") :]
        base = nlp_islands_dir or get_nlp_islands_dir()
        return load_local_jsonl_pairs(base / rel, max_examples=max_examples)

    try:
        ds = load_dataset("nyu-mll/blimp", config_name, split="train")
    except Exception:
        ds = load_dataset("blimp", config_name, split="train")

    pairs: list[dict[str, str]] = []
    for i, row in enumerate(ds):
        if max_examples is not None and i >= max_examples:
            break
        pairs.append({
            "pair_id": str(i),
            "sentence_good": row["sentence_good"],
            "sentence_bad": row["sentence_bad"],
            "linguistics_term": row.get("linguistics_term", ""),
            "UID": row.get("UID", config_name),
        })
    return pairs


def _load_wikitext2(split: str) -> Any:
    try:
        return load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    except Exception:
        return load_dataset("wikitext", "wikitext-2-raw-v1", split=split)


def get_or_build_gpt2_unigram_logprobs(
    tokenizer: PreTrainedTokenizerBase,
    cache_path: Path,
    smoothing_alpha: float = 1.0,
) -> torch.Tensor:
    """Estimate smoothed GPT-2 BPE unigram log-probabilities from WikiText-2 train split.

    Caches the resulting FloatTensor[vocab_size] to `cache_path` for reproducibility.
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    ds = _load_wikitext2("train")
    vocab_size = tokenizer.vocab_size
    counts = np.full(vocab_size, smoothing_alpha, dtype=np.float64)

    for row in ds:
        text = row["text"].strip()
        if not text or text.startswith("="):
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            np.add.at(counts, ids, 1.0)

    log_probs = np.log(counts) - np.log(counts.sum())
    tensor = torch.tensor(log_probs, dtype=torch.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, cache_path)
    return tensor


def load_neutral_reference_sentences(
    tokenizer: PreTrainedTokenizerBase,
    n_sentences: int = 200,
    min_tokens: int = 8,
    max_tokens: int = 32,
    seed: int = SEED,
) -> list[str]:
    """Load clean neutral English sentences from WikiText-2 validation split for mean ablation."""
    ds = _load_wikitext2("validation")
    candidates: list[str] = []
    for row in ds:
        text = row["text"].strip()
        if not text or text.startswith("="):
            continue
        # Split paragraphs into sentence-like segments
        for seg in text.split(". "):
            seg = seg.strip()
            if not seg:
                continue
            if not seg.endswith("."):
                seg = seg + "."
            n_toks = len(tokenizer.encode(seg, add_special_tokens=False))
            if min_tokens <= n_toks <= max_tokens:
                candidates.append(seg)

    rng = np.random.default_rng(seed)
    if len(candidates) <= n_sentences:
        return candidates
    idx = rng.choice(len(candidates), size=n_sentences, replace=False)
    return [candidates[int(i)] for i in sorted(idx)]
