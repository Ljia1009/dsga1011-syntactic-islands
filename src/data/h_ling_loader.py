"""Load Step 1 SLOR benchmarks and Step 2B H_ling declarative attention results from nlp_islands_attention."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import get_nlp_islands_dir

MODEL_DIMS: dict[str, tuple[int, int]] = {
    "gpt2-small": (12, 12),
    "gpt2-medium": (24, 16),
    "pythia-410m": (24, 16),
}


def _to_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(("true", "1"))


def load_step1_slor_summary(nlp_islands_dir: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load all Step 1 paired SLOR test tables from `nlp_islands_attention`."""
    base = nlp_islands_dir or get_nlp_islands_dir()
    sources = {
        "adjunct_island_orig_and_fronted": base / "results" / "paired_tests.csv",
        "finite_adjunct_balanced": base / "finite_adjunct_balanced_results" / "slor" / "paired_tests.csv",
        "finite_adjunct_extended": base / "finite_adjunct_extended_results" / "slor" / "paired_tests.csv",
        "complex_NP_island": base / "complex_np_results" / "paired_tests.csv",
        "wh_island": base / "wh_island_results" / "slor" / "paired_tests.csv",
    }
    out: dict[str, list[dict[str, Any]]] = {}
    for key, path in sources.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing Step 1 SLOR table: {path}")
        df = pd.read_csv(path)
        out[key] = df.to_dict(orient="records")
    return out


def load_step2b_global_attention(nlp_islands_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load Step 2B global (all-head average) declarative attention test results."""
    base = nlp_islands_dir or get_nlp_islands_dir()
    path = base / "global_island_attention_results" / "global_attention_tests.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Step 2B global attention table: {path}")
    return pd.read_csv(path).to_dict(orient="records")


def load_step2b_head_table(
    model_name: str = "gpt2-small",
    nlp_islands_dir: Path | None = None,
) -> pd.DataFrame:
    """Load and merge Step 2B per-head declarative attention stats across all 3 island types.

    Merges:
      - Finite Adjunct (balanced, N=680; bidirectional from island_attention_comparison_results
        plus single-dataset Holm from finite_adjunct_balanced_results)
      - Finite Adjunct (extended, N=900; sensitivity check)
      - Complex NP (N=1000; bidirectional from island_attention_comparison_results)
      - Wh-Island (N=1000; bidirectional from wh_island_results)

    Returns:
      DataFrame with one row per (layer, head) sorted by (layer, head).
    """
    if model_name not in MODEL_DIMS:
        raise ValueError(f"Unsupported Step 2B model: {model_name}. Expected one of {list(MODEL_DIMS)}")

    base = nlp_islands_dir or get_nlp_islands_dir()
    n_layers, n_heads = MODEL_DIMS[model_name]
    expected_n = n_layers * n_heads

    comp_df = pd.read_csv(base / "island_attention_comparison_results" / "all_head_statistics.csv")
    fa_solo_df = pd.read_csv(base / "finite_adjunct_balanced_results" / "attention" / "all_head_statistics.csv")
    fa_ext_df = pd.read_csv(base / "finite_adjunct_extended_results" / "attention" / "all_head_statistics.csv")
    wh_df = pd.read_csv(base / "wh_island_results" / "attention" / "all_head_statistics.csv")

    fa_comp = comp_df[(comp_df["model"] == model_name) & (comp_df["dataset"] == "finite_adjunct")].copy()
    cnp_comp = comp_df[(comp_df["model"] == model_name) & (comp_df["dataset"] == "complex_np")].copy()
    fa_solo = fa_solo_df[fa_solo_df["model"] == model_name].copy()
    fa_ext = fa_ext_df[fa_ext_df["model"] == model_name].copy()
    wh_sub = wh_df[wh_df["model"] == model_name].copy()

    for label, frame in [
        ("fa_comp", fa_comp),
        ("cnp_comp", cnp_comp),
        ("fa_solo", fa_solo),
        ("fa_ext", fa_ext),
        ("wh_sub", wh_sub),
    ]:
        if len(frame) != expected_n:
            raise ValueError(f"Expected {expected_n} rows for {model_name} in {label}, got {len(frame)}")

    # Select clean prefixed columns from each table
    fa = fa_comp[[
        "layer", "head",
        "mean_good", "mean_bad", "mean_difference_good_minus_bad",
        "t_good_minus_bad", "cohens_dz_good_minus_bad",
        "p_holm_good_gt_bad", "significant_good_gt_bad",
        "p_holm_bad_gt_good", "significant_bad_gt_good",
    ]].rename(columns={
        "mean_good": "fa_mean_good",
        "mean_bad": "fa_mean_bad",
        "mean_difference_good_minus_bad": "fa_mean_diff",
        "t_good_minus_bad": "fa_t",
        "cohens_dz_good_minus_bad": "fa_dz",
        "p_holm_good_gt_bad": "fa_p_holm_good_gt_bad",
        "significant_good_gt_bad": "fa_sig_good_gt_bad",
        "p_holm_bad_gt_good": "fa_p_holm_bad_gt_good",
        "significant_bad_gt_good": "fa_sig_bad_gt_good",
    })
    fa["fa_sig_good_gt_bad"] = _to_bool(fa["fa_sig_good_gt_bad"])
    fa["fa_sig_bad_gt_good"] = _to_bool(fa["fa_sig_bad_gt_good"])

    fa_s = fa_solo[["layer", "head", "p_holm", "significant"]].rename(columns={
        "p_holm": "fa_solo_p_holm",
        "significant": "fa_solo_sig",
    })
    fa_s["fa_solo_sig"] = _to_bool(fa_s["fa_solo_sig"])

    fa_e = fa_ext[["layer", "head", "mean_difference", "t_statistic", "cohens_dz", "significant"]].rename(columns={
        "mean_difference": "fa_ext_mean_diff",
        "t_statistic": "fa_ext_t",
        "cohens_dz": "fa_ext_dz",
        "significant": "fa_ext_sig",
    })
    fa_e["fa_ext_sig"] = _to_bool(fa_e["fa_ext_sig"])

    cnp = cnp_comp[[
        "layer", "head",
        "mean_good", "mean_bad", "mean_difference_good_minus_bad",
        "t_good_minus_bad", "cohens_dz_good_minus_bad",
        "p_holm_good_gt_bad", "significant_good_gt_bad",
        "p_holm_bad_gt_good", "significant_bad_gt_good",
    ]].rename(columns={
        "mean_good": "cnp_mean_good",
        "mean_bad": "cnp_mean_bad",
        "mean_difference_good_minus_bad": "cnp_mean_diff",
        "t_good_minus_bad": "cnp_t",
        "cohens_dz_good_minus_bad": "cnp_dz",
        "p_holm_good_gt_bad": "cnp_p_holm_good_gt_bad",
        "significant_good_gt_bad": "cnp_sig_good_gt_bad",
        "p_holm_bad_gt_good": "cnp_p_holm_bad_gt_good",
        "significant_bad_gt_good": "cnp_sig_bad_gt_good",
    })
    cnp["cnp_sig_good_gt_bad"] = _to_bool(cnp["cnp_sig_good_gt_bad"])
    cnp["cnp_sig_bad_gt_good"] = _to_bool(cnp["cnp_sig_bad_gt_good"])

    wh = wh_sub[[
        "layer", "head",
        "mean_good", "mean_bad", "mean_difference_good_minus_bad",
        "t_good_minus_bad", "cohens_dz_good_minus_bad",
        "p_holm_good_gt_bad", "significant_good_gt_bad",
        "p_holm_bad_gt_good", "significant_bad_gt_good",
    ]].rename(columns={
        "mean_good": "wh_mean_good",
        "mean_bad": "wh_mean_bad",
        "mean_difference_good_minus_bad": "wh_mean_diff",
        "t_good_minus_bad": "wh_t",
        "cohens_dz_good_minus_bad": "wh_dz",
        "p_holm_good_gt_bad": "wh_p_holm_good_gt_bad",
        "significant_good_gt_bad": "wh_sig_good_gt_bad",
        "p_holm_bad_gt_good": "wh_p_holm_bad_gt_good",
        "significant_bad_gt_good": "wh_sig_bad_gt_good",
    })
    wh["wh_sig_good_gt_bad"] = _to_bool(wh["wh_sig_good_gt_bad"])
    wh["wh_sig_bad_gt_good"] = _to_bool(wh["wh_sig_bad_gt_good"])

    merged = (
        fa.merge(fa_s, on=["layer", "head"], validate="one_to_one")
        .merge(fa_e, on=["layer", "head"], validate="one_to_one")
        .merge(cnp, on=["layer", "head"], validate="one_to_one")
        .merge(wh, on=["layer", "head"], validate="one_to_one")
    )
    merged["layer"] = merged["layer"].astype(int)
    merged["head"] = merged["head"].astype(int)
    merged["head_id"] = "L" + merged["layer"].astype(str) + "H" + merged["head"].astype(str)

    # Cross-island consensus summaries (good > bad)
    merged["sig_fa_and_cnp"] = merged["fa_sig_good_gt_bad"] & merged["cnp_sig_good_gt_bad"]
    merged["sig_all3"] = (
        merged["fa_sig_good_gt_bad"] & merged["cnp_sig_good_gt_bad"] & merged["wh_sig_good_gt_bad"]
    )
    merged["n_islands_sig_good_gt_bad"] = (
        merged["fa_sig_good_gt_bad"].astype(int)
        + merged["cnp_sig_good_gt_bad"].astype(int)
        + merged["wh_sig_good_gt_bad"].astype(int)
    )
    merged["mean_dz_fa_cnp"] = 0.5 * (merged["fa_dz"].fillna(0.0) + merged["cnp_dz"].fillna(0.0))
    merged["mean_dz_all3"] = (
        merged["fa_dz"].fillna(0.0) + merged["cnp_dz"].fillna(0.0) + merged["wh_dz"].fillna(0.0)
    ) / 3.0
    merged["min_dz_all3"] = np.minimum(
        np.minimum(merged["fa_dz"].fillna(0.0), merged["cnp_dz"].fillna(0.0)),
        merged["wh_dz"].fillna(0.0),
    )
    merged["fa_abs_t"] = merged["fa_t"].abs()

    return merged.sort_values(["layer", "head"]).reset_index(drop=True)


def build_h_ling_rankings(
    model_name: str = "gpt2-small",
    nlp_islands_dir: Path | None = None,
) -> dict[str, Any]:
    """Build canonical Step 2B H_ling rankings & significant sets for downstream patching/ablation."""
    df = load_step2b_head_table(model_name=model_name, nlp_islands_dir=nlp_islands_dir)
    n_layers, n_heads = MODEL_DIMS[model_name]

    def _order(frame: pd.DataFrame, cols: list[str], ascending: list[bool]) -> list[list[int]]:
        ordered = frame.sort_values(cols + ["layer", "head"], ascending=ascending + [True, True])
        return [[int(r.layer), int(r.head)] for r in ordered.itertuples()]

    ranked_heads: dict[str, list[list[int]]] = {
        "fa_t": _order(df, ["fa_t"], [False]),
        "fa_diff": _order(df, ["fa_mean_diff"], [False]),
        "fa_bad_gt_good_t": _order(df, ["fa_t"], [True]),
        "fa_abs_t": _order(df, ["fa_abs_t"], [False]),
        "fa_ext_t": _order(df, ["fa_ext_t"], [False]),
        "cnp_t": _order(df, ["cnp_t"], [False]),
        "cnp_diff": _order(df, ["cnp_mean_diff"], [False]),
        "wh_t": _order(df, ["wh_t"], [False]),
        "wh_diff": _order(df, ["wh_mean_diff"], [False]),
        "shared_fa_cnp_t": _order(df, ["sig_fa_and_cnp", "mean_dz_fa_cnp"], [False, False]),
        "shared_all3_t": _order(df, ["sig_all3", "n_islands_sig_good_gt_bad", "mean_dz_all3"], [False, False, False]),
    }

    def _sig_list(mask: pd.Series, sort_col: str, ascending: bool = False) -> list[list[int]]:
        sub = df[mask].sort_values([sort_col, "layer", "head"], ascending=[ascending, True, True])
        return [[int(r.layer), int(r.head)] for r in sub.itertuples()]

    significant_sets: dict[str, list[list[int]]] = {
        "fa_good_gt_bad": _sig_list(df["fa_sig_good_gt_bad"], "fa_t", ascending=False),
        "fa_bad_gt_good": _sig_list(df["fa_sig_bad_gt_good"], "fa_t", ascending=True),
        "cnp_good_gt_bad": _sig_list(df["cnp_sig_good_gt_bad"], "cnp_t", ascending=False),
        "wh_good_gt_bad": _sig_list(df["wh_sig_good_gt_bad"], "wh_t", ascending=False),
        "shared_fa_cnp": _sig_list(df["sig_fa_and_cnp"], "mean_dz_fa_cnp", ascending=False),
        "shared_all3": _sig_list(df["sig_all3"], "mean_dz_all3", ascending=False),
    }

    return {
        "schema_version": "1.0",
        "source": "step2b_nlp_islands_attention",
        "model": model_name,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "significant_counts": {k: len(v) for k, v in significant_sets.items()},
        "ranked_heads": ranked_heads,
        "significant_sets": significant_sets,
    }


def summarize_step2b_all_models(nlp_islands_dir: Path | None = None) -> dict[str, Any]:
    """Summarize Step 2B head counts and cross-island overlaps across all 3 benchmarked models."""
    out: dict[str, Any] = {}
    for m in MODEL_DIMS:
        rankings = build_h_ling_rankings(model_name=m, nlp_islands_dir=nlp_islands_dir)
        out[m] = {
            "total_heads": rankings["n_layers"] * rankings["n_heads"],
            "significant_counts": rankings["significant_counts"],
        }
    return out
