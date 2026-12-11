"""Token-Aligned 2x2 Minimal Quadruples (+Wh/-Wh x Non-Island/Island) for Adjunct Islands.

Template (12 tokens total with BOS prepended):
  Non-Island: "{matrix_subj} {matrix_verb} [who/that] {subj1} {ni_verb} {obj1} that {subj2} {gap_verb} {post_gap}."
  Island:     "{matrix_subj} {matrix_verb} [who/that] {subj1} {isl_verb} {obj1} {adj_sub} {subj2} {gap_verb} {post_gap}."
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from src.config import (
    DECL_FINAL_SLOT_INDICES,
    DECL_SLOT_INDICES,
    EXPECTED_DECL_FINAL_SEQ_LEN,
    EXPECTED_DECL_SEQ_LEN,
    EXPECTED_SEQ_LEN,
    SEED,
    SLOT_INDICES,
)

DECL_TARGET_NAME: str = "Bob"

# Candidate lexical pools (dynamically filtered to exact 1-token GPT-2 BPE)
CANDIDATE_MATRIX_FRAMES: list[tuple[str, str]] = [
    ("I", "know"),
    ("We", "know"),
    ("They", "know"),
    ("I", "knew"),
    ("She", "knew"),
    ("He", "knew"),
    ("I", "forgot"),
]

CANDIDATE_NAMES: list[str] = [
    "Derek", "Richard", "Mary", "John", "Sarah", "David", "James", "Robert",
    "Michael", "William", "Mark", "Paul", "Kevin", "Brian", "George", "Frank",
    "Scott", "Eric", "Lisa", "Susan", "Karen", "Nancy", "Laura", "Helen",
    "Anna", "Emma", "Rachel", "Daniel", "Peter", "Thomas", "Steven", "Andrew",
    "Chris", "Sam", "Tom", "Ben", "Alex", "Kate", "Jane", "Amy",
    "Adam", "Luke", "Jack", "Ryan", "Nick", "Greg", "Carl", "Jeff",
]

# Ditransitive clause-embedding verbs: "{subj1} {ni_verb} {obj1} that {subj2} ..."
CANDIDATE_NI_VERBS: list[str] = [
    "told", "warned", "informed", "reminded", "assured", "convinced",
    "promised", "taught", "showed", "persuaded",
]

# Transitive human-object verbs: "{subj1} {isl_verb} {obj1} {adj_sub} {subj2} ..."
CANDIDATE_ISL_VERBS: list[str] = [
    "hugged", "kissed", "called", "helped", "met", "saw", "visited",
    "thanked", "praised", "blamed", "watched", "greeted", "pushed",
    "missed", "stopped", "found", "liked", "loved", "hated", "followed",
    "noticed", "admired", "trusted", "ignored", "hired", "fired", "saved",
    "protected", "invited", "supported",
]

# Adjunct clause subordinators (create adjunct islands)
CANDIDATE_ADJ_SUBS: list[str] = [
    "after", "before", "while", "because", "when", "since", "once",
]

# Strictly transitive human-object embedded verbs (strongly require an object -> clear gap effect)
CANDIDATE_GAP_VERBS: list[str] = [
    "shocked", "annoyed", "scared", "surprised", "admired", "trusted",
    "respected", "ignored", "insulted", "thanked", "helped", "hired",
    "fired", "arrested", "injured", "killed", "saved", "protected",
    "followed", "noticed", "recognized", "visited", "invited", "warned",
    "convinced", "praised", "blamed", "kissed", "hugged", "loved",
    "hated", "liked", "hit", "beat", "pushed", "watched", "missed",
    "supported", "defended", "attacked", "questioned", "contacted",
    "avoided", "upset", "confused",
]

# Single-token post-gap adverbs (clearly non-NP continuations after the gap)
CANDIDATE_POST_GAPS: list[str] = [
    "yesterday", "today", "tonight", "recently", "earlier", "suddenly",
    "quickly", "quietly", "publicly", "privately", "repeatedly", "briefly",
    "twice", "again", "often", "here", "there", "immediately",
]


@dataclass
class AdjunctQuadruple:
    """One token-aligned 2x2 (+Wh/-Wh x Non-Island/Island) minimal quadruple."""

    quad_id: int
    split: str
    matrix_subj: str
    matrix_verb: str
    subj1: str
    ni_verb: str
    isl_verb: str
    obj1: str
    adj_sub: str
    subj2: str
    gap_verb: str
    post_gap: str
    ni_pos: str  # Non-Island, +Wh (grammatical)
    ni_neg: str  # Non-Island, -Wh (ungrammatical, missing object)
    i_pos: str   # Island, +Wh (ungrammatical, adjunct island violation)
    i_neg: str   # Island, -Wh (ungrammatical, missing object)
    post_gap_token_id: int
    # Matched declaratives for Step 2B / Proposal incoming-attention comparison:
    decl_ni: str = ""        # "{subj1} {ni_verb} {obj1} that {subj2} {gap_verb} Bob {post_gap}."
    decl_i: str = ""         # "{subj1} {isl_verb} {obj1} {adj_sub} {subj2} {gap_verb} Bob {post_gap}."
    decl_final_ni: str = ""  # "{subj1} {ni_verb} {obj1} that {subj2} {gap_verb} Bob." (Step 2B geometry)
    decl_final_i: str = ""   # "{subj1} {isl_verb} {obj1} {adj_sub} {subj2} {gap_verb} Bob." (Step 2B geometry)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AdjunctQuadruple":
        return cls(**d)


def _is_single_token(tokenizer: PreTrainedTokenizerBase, text: str) -> bool:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return len(ids) == 1


def filter_single_token_words(
    tokenizer: PreTrainedTokenizerBase,
    words: Sequence[str],
    leading_space: bool = True,
) -> list[str]:
    """Keep only words that encode to exactly 1 GPT-2 BPE token."""
    prefix = " " if leading_space else ""
    out: list[str] = []
    seen: set[str] = set()
    for w in words:
        if w not in seen and _is_single_token(tokenizer, prefix + w):
            out.append(w)
            seen.add(w)
    return out


def filter_matrix_frames(
    tokenizer: PreTrainedTokenizerBase,
    frames: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Keep only (matrix_subj, matrix_verb) pairs that tokenize to 2 exact tokens."""
    valid: list[tuple[str, str]] = []
    for subj, verb in frames:
        if _is_single_token(tokenizer, subj) and _is_single_token(tokenizer, " " + verb):
            ids = tokenizer.encode(f"{subj} {verb}", add_special_tokens=False)
            if len(ids) == 2:
                valid.append((subj, verb))
    return valid


def _encode_with_bos(tokenizer: PreTrainedTokenizerBase, sentence: str) -> list[int]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    return [bos_id] + tokenizer.encode(sentence, add_special_tokens=False)


def validate_quadruple_alignment(
    quad: AdjunctQuadruple,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[bool, str]:
    """Strictly verify 12-token BPE alignment and slot identities across all 4 conditions."""
    tok_ni_pos = _encode_with_bos(tokenizer, quad.ni_pos)
    tok_ni_neg = _encode_with_bos(tokenizer, quad.ni_neg)
    tok_i_pos = _encode_with_bos(tokenizer, quad.i_pos)
    tok_i_neg = _encode_with_bos(tokenizer, quad.i_neg)

    for name, toks in [
        ("ni_pos", tok_ni_pos),
        ("ni_neg", tok_ni_neg),
        ("i_pos", tok_i_pos),
        ("i_neg", tok_i_neg),
    ]:
        if len(toks) != EXPECTED_SEQ_LEN:
            return False, f"{name} length {len(toks)} != {EXPECTED_SEQ_LEN}: {toks}"

    who_id = tokenizer.encode(" who", add_special_tokens=False)[0]
    that_id = tokenizer.encode(" that", add_special_tokens=False)[0]
    punct_id = tokenizer.encode(".", add_special_tokens=False)[0]
    expected_pg_id = tokenizer.encode(" " + quad.post_gap, add_special_tokens=False)[0]

    filler_pos = SLOT_INDICES["filler"]
    mv_pos = SLOT_INDICES["main_verb"]
    ib_pos = SLOT_INDICES["island_boundary"]
    pg_pos = SLOT_INDICES["post_gap"]
    punct_pos = SLOT_INDICES["punct"]

    # Check filler tokens
    if tok_ni_pos[filler_pos] != who_id or tok_i_pos[filler_pos] != who_id:
        return False, "Filler token for +Wh is not ' who'"
    if tok_ni_neg[filler_pos] != that_id or tok_i_neg[filler_pos] != that_id:
        return False, "Filler token for -Wh is not ' that'"

    # Check +/-Wh identity everywhere except filler_pos
    for pos in range(EXPECTED_SEQ_LEN):
        if pos == filler_pos:
            continue
        if tok_ni_pos[pos] != tok_ni_neg[pos]:
            return False, f"NI +Wh/-Wh mismatch at pos {pos}"
        if tok_i_pos[pos] != tok_i_neg[pos]:
            return False, f"I +Wh/-Wh mismatch at pos {pos}"

    # Check Non-Island vs Island identity everywhere except main_verb and island_boundary
    for pos in range(EXPECTED_SEQ_LEN):
        if pos in (mv_pos, ib_pos):
            continue
        if tok_ni_pos[pos] != tok_i_pos[pos]:
            return False, f"NI/I +Wh mismatch at pos {pos}"
        if tok_ni_neg[pos] != tok_i_neg[pos]:
            return False, f"NI/I -Wh mismatch at pos {pos}"

    # Check island boundary differs (complementizer " that" vs adjunct subordinator)
    if tok_ni_pos[ib_pos] != that_id:
        return False, "NI island_boundary is not ' that'"
    if tok_i_pos[ib_pos] == that_id:
        return False, "I island_boundary equals ' that'"

    # Check post_gap and punct token IDs
    if tok_ni_pos[pg_pos] != expected_pg_id or quad.post_gap_token_id != expected_pg_id:
        return False, "post_gap token ID mismatch"
    if tok_ni_pos[punct_pos] != punct_id:
        return False, "punct token ID is not '.'"

    # If matched declaratives are populated, strictly verify their BPE token alignment as well
    if quad.decl_ni or quad.decl_i or quad.decl_final_ni or quad.decl_final_i:
        ok_d, msg_d = validate_declarative_alignment(quad, tokenizer)
        if not ok_d:
            return False, msg_d

    return True, "ok"


def validate_declarative_alignment(
    quad: AdjunctQuadruple,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[bool, str]:
    """Strictly verify token alignment of matched declaratives (both post-gap & Step 2B period-adjacent)."""
    that_id = tokenizer.encode(" that", add_special_tokens=False)[0]
    bob_id = tokenizer.encode(" " + DECL_TARGET_NAME, add_special_tokens=False)[0]
    punct_id = tokenizer.encode(".", add_special_tokens=False)[0]
    expected_pg_id = tokenizer.encode(" " + quad.post_gap, add_special_tokens=False)[0]

    # 1. With post-gap adverb (10 tokens with BOS)
    d_ni = _encode_with_bos(tokenizer, quad.decl_ni)
    d_i = _encode_with_bos(tokenizer, quad.decl_i)
    if len(d_ni) != EXPECTED_DECL_SEQ_LEN or len(d_i) != EXPECTED_DECL_SEQ_LEN:
        return False, f"decl length mismatch: ni={len(d_ni)}, i={len(d_i)} (expected {EXPECTED_DECL_SEQ_LEN})"
    mv_d = DECL_SLOT_INDICES["main_verb"]
    ib_d = DECL_SLOT_INDICES["island_boundary"]
    for pos in range(EXPECTED_DECL_SEQ_LEN):
        if pos in (mv_d, ib_d):
            continue
        if d_ni[pos] != d_i[pos]:
            return False, f"decl NI/I mismatch at pos {pos}"
    if d_ni[ib_d] != that_id or d_i[ib_d] == that_id:
        return False, "decl island_boundary token mismatch"
    if d_ni[DECL_SLOT_INDICES["target"]] != bob_id:
        return False, "decl target is not ' Bob'"
    if d_ni[DECL_SLOT_INDICES["post_gap"]] != expected_pg_id:
        return False, "decl post_gap mismatch"
    if d_ni[DECL_SLOT_INDICES["punct"]] != punct_id:
        return False, "decl punct is not '.'"

    # 2. Period-adjacent Step 2B geometry (9 tokens with BOS)
    df_ni = _encode_with_bos(tokenizer, quad.decl_final_ni)
    df_i = _encode_with_bos(tokenizer, quad.decl_final_i)
    if len(df_ni) != EXPECTED_DECL_FINAL_SEQ_LEN or len(df_i) != EXPECTED_DECL_FINAL_SEQ_LEN:
        return (
            False,
            f"decl_final length mismatch: ni={len(df_ni)}, i={len(df_i)} (expected {EXPECTED_DECL_FINAL_SEQ_LEN})",
        )
    mv_f = DECL_FINAL_SLOT_INDICES["main_verb"]
    ib_f = DECL_FINAL_SLOT_INDICES["island_boundary"]
    for pos in range(EXPECTED_DECL_FINAL_SEQ_LEN):
        if pos in (mv_f, ib_f):
            continue
        if df_ni[pos] != df_i[pos]:
            return False, f"decl_final NI/I mismatch at pos {pos}"
    if df_ni[ib_f] != that_id or df_i[ib_f] == that_id:
        return False, "decl_final island_boundary token mismatch"
    if df_ni[DECL_FINAL_SLOT_INDICES["target"]] != bob_id:
        return False, "decl_final target is not ' Bob'"
    if df_ni[DECL_FINAL_SLOT_INDICES["punct"]] != punct_id:
        return False, "decl_final punct is not '.'"

    return True, "ok"


def _split_pool(items: list[Any], rng: np.random.Generator) -> tuple[list[Any], list[Any]]:
    """Deterministically partition a list into two disjoint halves."""
    perm = list(items)
    rng.shuffle(perm)
    mid = len(perm) // 2
    return perm[:mid], perm[mid:]


def _build_split(
    split_name: str,
    n_quadruples: int,
    start_id: int,
    tokenizer: PreTrainedTokenizerBase,
    matrix_frames: list[tuple[str, str]],
    names: list[str],
    ni_verbs: list[str],
    isl_verbs: list[str],
    adj_subs: list[str],
    gap_verbs: list[str],
    post_gaps: list[str],
    rng: np.random.Generator,
) -> list[AdjunctQuadruple]:
    """Sample n_quadruples stratified across adj_subs with guaranteed BPE alignment."""
    quads: list[AdjunctQuadruple] = []
    seen_keys: set[tuple[str, ...]] = set()
    attempts = 0
    max_attempts = n_quadruples * 50

    while len(quads) < n_quadruples and attempts < max_attempts:
        attempts += 1
        adj_sub = adj_subs[len(quads) % len(adj_subs)]
        m_subj, m_verb = matrix_frames[int(rng.integers(0, len(matrix_frames)))]
        subj1, obj1, subj2 = rng.choice(names, size=3, replace=False).tolist()
        ni_verb = ni_verbs[int(rng.integers(0, len(ni_verbs)))]
        isl_verb = isl_verbs[int(rng.integers(0, len(isl_verbs)))]
        if isl_verb == ni_verb:
            continue
        gap_verb = gap_verbs[int(rng.integers(0, len(gap_verbs)))]
        if gap_verb in (ni_verb, isl_verb):
            continue
        post_gap = post_gaps[int(rng.integers(0, len(post_gaps)))]

        key = (m_subj, m_verb, subj1, ni_verb, isl_verb, obj1, adj_sub, subj2, gap_verb, post_gap)
        if key in seen_keys:
            continue

        ni_pos = f"{m_subj} {m_verb} who {subj1} {ni_verb} {obj1} that {subj2} {gap_verb} {post_gap}."
        ni_neg = f"{m_subj} {m_verb} that {subj1} {ni_verb} {obj1} that {subj2} {gap_verb} {post_gap}."
        i_pos = f"{m_subj} {m_verb} who {subj1} {isl_verb} {obj1} {adj_sub} {subj2} {gap_verb} {post_gap}."
        i_neg = f"{m_subj} {m_verb} that {subj1} {isl_verb} {obj1} {adj_sub} {subj2} {gap_verb} {post_gap}."
        decl_ni = f"{subj1} {ni_verb} {obj1} that {subj2} {gap_verb} {DECL_TARGET_NAME} {post_gap}."
        decl_i = f"{subj1} {isl_verb} {obj1} {adj_sub} {subj2} {gap_verb} {DECL_TARGET_NAME} {post_gap}."
        decl_final_ni = f"{subj1} {ni_verb} {obj1} that {subj2} {gap_verb} {DECL_TARGET_NAME}."
        decl_final_i = f"{subj1} {isl_verb} {obj1} {adj_sub} {subj2} {gap_verb} {DECL_TARGET_NAME}."

        pg_id = tokenizer.encode(" " + post_gap, add_special_tokens=False)[0]
        quad = AdjunctQuadruple(
            quad_id=start_id + len(quads),
            split=split_name,
            matrix_subj=m_subj,
            matrix_verb=m_verb,
            subj1=subj1,
            ni_verb=ni_verb,
            isl_verb=isl_verb,
            obj1=obj1,
            adj_sub=adj_sub,
            subj2=subj2,
            gap_verb=gap_verb,
            post_gap=post_gap,
            ni_pos=ni_pos,
            ni_neg=ni_neg,
            i_pos=i_pos,
            i_neg=i_neg,
            post_gap_token_id=pg_id,
            decl_ni=decl_ni,
            decl_i=decl_i,
            decl_final_ni=decl_final_ni,
            decl_final_i=decl_final_i,
        )
        ok, _ = validate_quadruple_alignment(quad, tokenizer)
        if ok:
            seen_keys.add(key)
            quads.append(quad)

    if len(quads) < n_quadruples:
        raise RuntimeError(
            f"Could only generate {len(quads)}/{n_quadruples} aligned quadruples for {split_name}"
        )
    return quads


def generate_disjoint_quadruple_splits(
    tokenizer: PreTrainedTokenizerBase,
    n_discovery: int = 128,
    n_test: int = 128,
    seed: int = SEED,
) -> tuple[list[AdjunctQuadruple], list[AdjunctQuadruple], dict[str, Any]]:
    """Generate lexically disjoint Discovery and Test splits of token-aligned 2x2 quadruples.

    Names, main verbs (NI & Island), embedded gap verbs, and post-gap adverbs are
    partitioned into strictly disjoint halves between Discovery and Test splits,
    while both splits stratify evenly across all valid adjunct subordinators.
    """
    rng = np.random.default_rng(seed)

    frames = filter_matrix_frames(tokenizer, CANDIDATE_MATRIX_FRAMES)
    names = filter_single_token_words(tokenizer, CANDIDATE_NAMES, leading_space=True)
    ni_verbs = filter_single_token_words(tokenizer, CANDIDATE_NI_VERBS, leading_space=True)
    isl_verbs = filter_single_token_words(tokenizer, CANDIDATE_ISL_VERBS, leading_space=True)
    adj_subs = filter_single_token_words(tokenizer, CANDIDATE_ADJ_SUBS, leading_space=True)
    gap_verbs = filter_single_token_words(tokenizer, CANDIDATE_GAP_VERBS, leading_space=True)
    post_gaps = filter_single_token_words(tokenizer, CANDIDATE_POST_GAPS, leading_space=True)

    # Ensure gap_verbs and isl_verbs overlap doesn't cause cross-split leakage
    names_d, names_t = _split_pool(names, rng)
    ni_d, ni_t = _split_pool(ni_verbs, rng)
    isl_d, isl_t = _split_pool(isl_verbs, rng)
    gap_d, gap_t = _split_pool(gap_verbs, rng)
    pg_d, pg_t = _split_pool(post_gaps, rng)

    for label, pool in [
        ("names_d", names_d), ("names_t", names_t),
        ("ni_d", ni_d), ("ni_t", ni_t),
        ("isl_d", isl_d), ("isl_t", isl_t),
        ("gap_d", gap_d), ("gap_t", gap_t),
        ("pg_d", pg_d), ("pg_t", pg_t),
        ("adj_subs", adj_subs),
    ]:
        if len(pool) < 3:
            raise ValueError(f"Filtered lexical pool '{label}' too small: {pool}")

    discovery = _build_split(
        split_name="discovery",
        n_quadruples=n_discovery,
        start_id=0,
        tokenizer=tokenizer,
        matrix_frames=frames,
        names=names_d,
        ni_verbs=ni_d,
        isl_verbs=isl_d,
        adj_subs=adj_subs,
        gap_verbs=gap_d,
        post_gaps=pg_d,
        rng=rng,
    )
    test = _build_split(
        split_name="test",
        n_quadruples=n_test,
        start_id=n_discovery,
        tokenizer=tokenizer,
        matrix_frames=frames,
        names=names_t,
        ni_verbs=ni_t,
        isl_verbs=isl_t,
        adj_subs=adj_subs,
        gap_verbs=gap_t,
        post_gaps=pg_t,
        rng=rng,
    )

    metadata = {
        "seed": seed,
        "n_discovery": len(discovery),
        "n_test": len(test),
        "seq_len_with_bos": EXPECTED_SEQ_LEN,
        "slot_indices": SLOT_INDICES,
        "adj_subordinators": adj_subs,
        "matrix_frames": [list(f) for f in frames],
        "pools": {
            "discovery": {
                "names": names_d,
                "ni_verbs": ni_d,
                "isl_verbs": isl_d,
                "gap_verbs": gap_d,
                "post_gaps": pg_d,
            },
            "test": {
                "names": names_t,
                "ni_verbs": ni_t,
                "isl_verbs": isl_t,
                "gap_verbs": gap_t,
                "post_gaps": pg_t,
            },
        },
    }
    return discovery, test, metadata


def save_quadruples_jsonl(quads: Sequence[AdjunctQuadruple], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in quads:
            f.write(json.dumps(q.to_dict()) + "\n")


def load_quadruples_jsonl(path: Path) -> list[AdjunctQuadruple]:
    quads: list[AdjunctQuadruple] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                quads.append(AdjunctQuadruple.from_dict(json.loads(line)))
    return quads


def quadruples_to_token_tensors(
    quads: Sequence[AdjunctQuadruple],
    tokenizer: PreTrainedTokenizerBase,
    device: str | torch.device,
) -> dict[str, torch.Tensor | int]:
    """Convert quadruples into aligned [N, 12] token tensors on `device`."""
    ni_pos = torch.tensor([_encode_with_bos(tokenizer, q.ni_pos) for q in quads], dtype=torch.long, device=device)
    ni_neg = torch.tensor([_encode_with_bos(tokenizer, q.ni_neg) for q in quads], dtype=torch.long, device=device)
    i_pos = torch.tensor([_encode_with_bos(tokenizer, q.i_pos) for q in quads], dtype=torch.long, device=device)
    i_neg = torch.tensor([_encode_with_bos(tokenizer, q.i_neg) for q in quads], dtype=torch.long, device=device)
    post_gap_ids = torch.tensor([q.post_gap_token_id for q in quads], dtype=torch.long, device=device)
    obj_pronoun_id = tokenizer.encode(" him", add_special_tokens=False)[0]
    punct_id = tokenizer.encode(".", add_special_tokens=False)[0]
    return {
        "ni_pos": ni_pos,
        "ni_neg": ni_neg,
        "i_pos": i_pos,
        "i_neg": i_neg,
        "post_gap_ids": post_gap_ids,
        "obj_pronoun_id": obj_pronoun_id,
        "punct_id": punct_id,
    }


def quadruples_to_declarative_tensors(
    quads: Sequence[AdjunctQuadruple],
    tokenizer: PreTrainedTokenizerBase,
    device: str | torch.device,
) -> dict[str, torch.Tensor]:
    """Convert matched declaratives into aligned [N, 10] and [N, 9] token tensors on `device`."""
    decl_ni = torch.tensor(
        [_encode_with_bos(tokenizer, q.decl_ni) for q in quads], dtype=torch.long, device=device
    )
    decl_i = torch.tensor(
        [_encode_with_bos(tokenizer, q.decl_i) for q in quads], dtype=torch.long, device=device
    )
    decl_final_ni = torch.tensor(
        [_encode_with_bos(tokenizer, q.decl_final_ni) for q in quads], dtype=torch.long, device=device
    )
    decl_final_i = torch.tensor(
        [_encode_with_bos(tokenizer, q.decl_final_i) for q in quads], dtype=torch.long, device=device
    )
    return {
        "decl_ni": decl_ni,
        "decl_i": decl_i,
        "decl_final_ni": decl_final_ni,
        "decl_final_i": decl_final_i,
    }
