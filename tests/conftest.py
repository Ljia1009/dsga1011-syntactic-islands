"""Shared pytest fixtures for mechanistic interpretability tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.quadruples import generate_disjoint_quadruple_splits
from src.model_utils import load_gpt2_small


@pytest.fixture(scope="session")
def model():
    return load_gpt2_small()


@pytest.fixture(scope="session")
def small_quads(model):
    disc, test, meta = generate_disjoint_quadruple_splits(
        model.tokenizer, n_discovery=16, n_test=16, seed=123
    )
    return disc, test, meta
