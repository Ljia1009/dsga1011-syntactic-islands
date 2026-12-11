"""Shared configuration constants, slot definitions, and output paths."""

from __future__ import annotations

from pathlib import Path

MODEL_NAME: str = "gpt2"  # Official HuggingFace name for gpt2-small (12L, 12H, 124M)
N_LAYERS: int = 12
N_HEADS: int = 12
D_HEAD: int = 64
SEED: int = 42

# Canonical token positions for the 12-token (with BOS) adjunct island quadruples:
#   [0: BOS] [1: I] [2: know] [3: who/that] [4: Derek] [5: told/hugged]
#   [6: Richard] [7: that/after] [8: Mary] [9: shocked] [10: yesterday] [11: .]
SLOT_INDICES: dict[str, int] = {
    "bos": 0,
    "matrix_subj": 1,
    "matrix_verb": 2,
    "filler": 3,
    "subj1": 4,
    "main_verb": 5,
    "obj1": 6,
    "island_boundary": 7,
    "subj2": 8,
    "gap_verb": 9,
    "post_gap": 10,
    "punct": 11,
}

EXPECTED_SEQ_LEN: int = len(SLOT_INDICES)  # 12

# Canonical token positions for matched declaratives (with post-gap adverb, 10 tokens with BOS):
#   [0: BOS] [1: Derek] [2: told/hugged] [3: Richard] [4: that/after]
#   [5: Mary] [6: shocked] [7: Bob] [8: yesterday] [9: .]
DECL_SLOT_INDICES: dict[str, int] = {
    "bos": 0,
    "subj1": 1,
    "main_verb": 2,
    "obj1": 3,
    "island_boundary": 4,
    "subj2": 5,
    "gap_verb": 6,
    "target": 7,
    "post_gap": 8,
    "punct": 9,
}
EXPECTED_DECL_SEQ_LEN: int = len(DECL_SLOT_INDICES)  # 10

# Period-adjacent declarative variant matching Step 2B's exact query-key geometry (9 tokens with BOS):
#   [0: BOS] [1: Derek] [2: told/hugged] [3: Richard] [4: that/after]
#   [5: Mary] [6: shocked] [7: Bob] [8: .]
DECL_FINAL_SLOT_INDICES: dict[str, int] = {
    "bos": 0,
    "subj1": 1,
    "main_verb": 2,
    "obj1": 3,
    "island_boundary": 4,
    "subj2": 5,
    "gap_verb": 6,
    "target": 7,
    "punct": 8,
}
EXPECTED_DECL_FINAL_SEQ_LEN: int = len(DECL_FINAL_SLOT_INDICES)  # 9

# Core finite-adjunct subordinators used in Step 1's position-matched finite_adjunct_balanced benchmark
STEP1_CORE_SUBORDINATORS: tuple[str, ...] = ("after", "before", "while")

# Positions where Non-Island and Island activations can differ (pos 0..4 are identical)
KEY_PATCH_POSITIONS: list[str] = [
    "main_verb",
    "obj1",
    "island_boundary",
    "subj2",
    "gap_verb",
    "post_gap",
]

# BLiMP / Step 1 paradigms for Stage 3.3 cross-island transfer
BLIMP_PARADIGMS: dict[str, str] = {
    "finite_adjunct_balanced": "local:finite_adjunct_balanced_results/finite_adjunct_questions.jsonl",
    "adjunct_island": "local:data/adjunct_island.jsonl",
    "complex_NP_island": "local:data/complex_NP_island.jsonl",
    "wh_island": "local:wh_island_results/wh_island_questions.jsonl",
    "non_island_control": "regular_plural_subject_verb_agreement_1",
}

DEFAULT_TOP_KS: tuple[int, ...] = (1, 3, 5, 10, 15, 20)
PRIMARY_K: int = 10


def get_project_root() -> Path:
    """Return the root directory of the repository."""
    return Path(__file__).resolve().parent.parent


def get_nlp_islands_dir(root: Path | None = None) -> Path:
    """Return the Step 1 & Step 2B results directory (`nlp_islands_attention`)."""
    return (root or get_project_root()) / "nlp_islands_attention"


def get_data_dir(root: Path | None = None) -> Path:
    path = (root or get_project_root()) / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_results_dir(stage: str, root: Path | None = None) -> Path:
    path = (root or get_project_root()) / "results" / stage
    path.mkdir(parents=True, exist_ok=True)
    return path
