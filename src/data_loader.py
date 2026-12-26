"""Data loading, cleaning, and deduplication for public alloy benchmarks.

Supports:
  1. Matbench steels benchmark (`matbench_steels`, 312 experimental steels,
     yield strength in MPa) via `matminer.datasets.load_dataset`.
  2. Any public alloy CSV (e.g., Kaggle Steel Strength dataset) with either
     a chemical formula column or elemental composition columns (wt.% or at.%).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.featurizer import ELEMENT_PROPERTIES, parse_formula

logger = logging.getLogger(__name__)

# Lowercase symbol lookup for auto-detecting CSV element columns
_LOWER_TO_SYMBOL: Dict[str, str] = {sym.lower(): sym for sym in ELEMENT_PROPERTIES}


def _load_matbench_steels(cache_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the public `matbench_steels` dataset via matminer or local cache."""
    if cache_path is not None and cache_path.exists():
        logger.info("Loading cached matbench_steels dataset from %s", cache_path)
        return pd.read_csv(cache_path)

    try:
        from matminer.datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "matminer is required to download `matbench_steels`. "
            "Install it with `pip install matminer` or supply a local CSV via `--data-path`."
        ) from exc

    logger.info("Downloading public benchmark dataset `matbench_steels` via matminer...")
    df = load_dataset("matbench_steels")
    df = df.rename(columns={"composition": "formula"})

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        logger.info("Cached matbench_steels to %s (%d rows)", cache_path, len(df))

    return df


def _detect_element_columns(df: pd.DataFrame, explicit_cols: Optional[List[str]] = None) -> List[str]:
    """Identify elemental composition columns in a tabular CSV."""
    if explicit_cols:
        missing = [c for c in explicit_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Configured element_cols not found in CSV: {missing}")
        return explicit_cols

    detected: List[str] = []
    for col in df.columns:
        key = str(col).strip().lower().replace("_wt", "").replace("(%)", "").strip()
        if key in _LOWER_TO_SYMBOL and pd.api.types.is_numeric_dtype(df[col]):
            detected.append(col)
    return detected


def _build_canonical_formula_from_row(
    row: pd.Series, element_cols: List[str], decimals: int = 4
) -> str:
    """Build a canonical chemical formula string from numeric element columns."""
    parts: List[str] = []
    for col in sorted(element_cols):
        val = float(row[col])
        if np.isnan(val) or val <= 0.0:
            continue
        key = str(col).strip().lower().replace("_wt", "").replace("(%)", "").strip()
        sym = _LOWER_TO_SYMBOL.get(key, col)
        parts.append(f"{sym}{val:.{decimals}f}")
    return "".join(parts)


def extract_composition_table(
    df: pd.DataFrame,
    formula_col: str = "formula",
    element_cols: Optional[List[str]] = None,
    input_is_wt_pct: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Convert raw dataframe into aligned (atomic_fractions, weight_percents, canonical_formulas).

    Handles both formula-based datasets (like `matbench_steels`) and
    tabular elemental-column datasets (like Kaggle `steel_strength.csv`).
    """
    has_formula = formula_col in df.columns

    if has_formula:
        parsed_rows: List[Dict[str, float]] = [parse_formula(f) for f in df[formula_col].astype(str)]
        all_elements = sorted({el for row in parsed_rows for el in row.keys()})
        raw_df = pd.DataFrame(
            [{el: row.get(el, 0.0) for el in all_elements} for row in parsed_rows],
            index=df.index,
            dtype=float,
        )
        # Note: matbench_steels formulas are written in molar/atomic stoichiometries
        is_wt = False
        canonical_formulas = df[formula_col].astype(str).str.strip()
    else:
        det_cols = _detect_element_columns(df, element_cols)
        if not det_cols:
            raise ValueError(
                f"Neither formula column '{formula_col}' nor elemental columns were found. "
                f"Available columns: {list(df.columns)}"
            )
        rename_map = {
            col: _LOWER_TO_SYMBOL[str(col).strip().lower().replace("_wt", "").replace("(%)", "").strip()]
            for col in det_cols
        }
        raw_df = df[det_cols].rename(columns=rename_map).fillna(0.0).astype(float)
        # Fill balance Fe if wt.% columns sum to much less than 100 and Fe is missing
        is_wt = input_is_wt_pct
        if is_wt and "Fe" not in raw_df.columns:
            row_sum = raw_df.sum(axis=1)
            if (row_sum < 95.0).all() and (row_sum >= 0.0).all():
                logger.info("Column 'Fe' absent; computing Fe balance as 100 - sum(other elements).")
                raw_df["Fe"] = (100.0 - row_sum).clip(lower=0.0)
        canonical_formulas = df.apply(
            lambda r: _build_canonical_formula_from_row(r, det_cols), axis=1
        )

    # Ensure strictly non-negative compositions
    raw_df = raw_df.clip(lower=0.0)

    # Compute atomic fractions and weight percentages
    atomic_weights = np.array([ELEMENT_PROPERTIES[el]["atomic_mass"] for el in raw_df.columns])
    values = raw_df.to_numpy(dtype=float)

    if is_wt:
        wt_sum = np.where(values.sum(axis=1, keepdims=True) > 0, values.sum(axis=1, keepdims=True), 1.0)
        wt_pct = (values / wt_sum) * 100.0
        moles = wt_pct / atomic_weights
        mole_sum = np.where(moles.sum(axis=1, keepdims=True) > 0, moles.sum(axis=1, keepdims=True), 1.0)
        at_frac = moles / mole_sum
    else:
        at_sum = np.where(values.sum(axis=1, keepdims=True) > 0, values.sum(axis=1, keepdims=True), 1.0)
        at_frac = values / at_sum
        masses = at_frac * atomic_weights
        mass_sum = np.where(masses.sum(axis=1, keepdims=True) > 0, masses.sum(axis=1, keepdims=True), 1.0)
        wt_pct = (masses / mass_sum) * 100.0

    at_frac_df = pd.DataFrame(at_frac, columns=raw_df.columns, index=df.index)
    wt_pct_df = pd.DataFrame(wt_pct, columns=raw_df.columns, index=df.index)
    return at_frac_df, wt_pct_df, canonical_formulas


def deduplicate_dataset(
    df: pd.DataFrame,
    canonical_formulas: pd.Series,
    target_col: str,
    strategy: str = "mean",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Deduplicate identical alloy compositions before splitting to avoid leakage."""
    if strategy == "none":
        return df.reset_index(drop=True), canonical_formulas.reset_index(drop=True)

    work = df.copy()
    work["__canonical_formula__"] = canonical_formulas.values
    initial_n = len(work)

    if strategy == "drop_duplicates":
        work = work.drop_duplicates(subset=["__canonical_formula__"], keep="first")
    elif strategy == "mean":
        # Average target for identical compositions; keep first metadata row
        agg_dict = {col: "first" for col in work.columns if col not in (target_col, "__canonical_formula__")}
        agg_dict[target_col] = "mean"
        work = work.groupby("__canonical_formula__", as_index=False).agg(agg_dict)
    else:
        raise ValueError(f"Unknown deduplicate_strategy: {strategy}")

    removed = initial_n - len(work)
    if removed > 0:
        logger.info("Deduplication (%s): %d -> %d rows (%d merged/removed).", strategy, initial_n, len(work), removed)

    cleaned_formulas = work.pop("__canonical_formula__").reset_index(drop=True)
    return work.reset_index(drop=True), cleaned_formulas


def load_alloy_dataset(
    config: dict,
    data_path_override: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load, validate, clean, and return (at_frac_df, wt_pct_df, y, canonical_formulas)."""
    data_cfg = config["data"]
    source = "csv" if data_path_override else data_cfg.get("source", "matbench_steels")
    target_col = data_cfg.get("target_col", "yield strength")
    formula_col = data_cfg.get("formula_col", "formula")

    if source == "matbench_steels":
        cache_path = Path(data_cfg.get("cache_path", "data/matbench_steels_cached.csv"))
        raw_df = _load_matbench_steels(cache_path=cache_path)
    elif source == "csv":
        csv_path = Path(data_path_override or data_cfg["csv_path"])
        if not csv_path.exists():
            raise FileNotFoundError(
                f"CSV dataset not found at '{csv_path}'. "
                "Place a public alloy CSV there or pass `--data-path`."
            )
        logger.info("Loading alloy CSV from %s", csv_path)
        raw_df = pd.read_csv(csv_path)
    else:
        raise ValueError(f"Unsupported data.source: {source}. Use 'matbench_steels' or 'csv'.")

    # Case-insensitive fallback match for target column
    if target_col not in raw_df.columns:
        lower_map = {c.lower().strip(): c for c in raw_df.columns}
        if target_col.lower().strip() in lower_map:
            target_col = lower_map[target_col.lower().strip()]
        else:
            raise ValueError(
                f"Target column '{target_col}' not found. Available columns: {list(raw_df.columns)}"
            )

    # Drop missing or non-positive target values
    raw_df = raw_df.copy()
    raw_df[target_col] = pd.to_numeric(raw_df[target_col], errors="coerce")
    before_drop = len(raw_df)
    raw_df = raw_df.dropna(subset=[target_col])
    raw_df = raw_df[raw_df[target_col] > 0].reset_index(drop=True)
    if len(raw_df) < before_drop:
        logger.info("Removed %d rows with missing or non-positive target values.", before_drop - len(raw_df))

    at_frac_df, wt_pct_df, canonical_formulas = extract_composition_table(
        raw_df,
        formula_col=formula_col,
        element_cols=data_cfg.get("element_cols") or None,
        input_is_wt_pct=bool(data_cfg.get("input_is_wt_pct", True)),
    )

    # Combine for deduplication so composition arrays stay perfectly aligned with y
    combined = pd.concat(
        [
            at_frac_df.add_prefix("at__"),
            wt_pct_df.add_prefix("wt__"),
            raw_df[[target_col]].rename(columns={target_col: "__target__"}),
        ],
        axis=1,
    )
    combined, cleaned_formulas = deduplicate_dataset(
        combined,
        canonical_formulas,
        target_col="__target__",
        strategy=data_cfg.get("deduplicate_strategy", "mean"),
    )

    at_cols = [c for c in combined.columns if c.startswith("at__")]
    wt_cols = [c for c in combined.columns if c.startswith("wt__")]
    clean_at = combined[at_cols].rename(columns=lambda c: c.replace("at__", "", 1))
    clean_wt = combined[wt_cols].rename(columns=lambda c: c.replace("wt__", "", 1))
    y = combined["__target__"].astype(float).rename(target_col)

    logger.info(
        "Dataset ready: %d unique alloys, %d elements, target mean=%.1f, std=%.1f %s",
        len(y),
        clean_at.shape[1],
        y.mean(),
        y.std(),
        data_cfg.get("target_unit", "MPa"),
    )
    return clean_at, clean_wt, y, cleaned_formulas
