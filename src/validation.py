"""Leak-free composition-group cross-validation and leakage audit utilities.

Prevents near-duplicate alloy compositions from leaking across train and test
folds by grouping alloys via rounded composition signatures or KMeans clusters.
"""

from __future__ import annotations

import logging
from typing import Iterator, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_composition_groups(
    wt_pct_df: pd.DataFrame,
    strategy: str = "rounded_composition",
    rounding_decimals: int = 1,
    n_clusters: int = 25,
    random_state: int = 42,
) -> np.ndarray:
    """Assign each alloy to a leak-free composition group ID.

    Args:
        wt_pct_df: DataFrame of elemental weight percentages.
        strategy: "rounded_composition" or "kmeans_clusters".
        rounding_decimals: Decimal places for rounding wt.% signatures.
        n_clusters: Number of clusters when strategy == "kmeans_clusters".
        random_state: Seed for KMeans reproducibility.

    Returns:
        1D numpy array of group labels aligned with wt_pct_df rows.
    """
    if strategy == "rounded_composition":
        rounded = wt_pct_df.round(decimals=rounding_decimals)
        # Convert each row into an immutable rounded composition signature string
        signatures = rounded.apply(
            lambda row: "|".join(f"{col}:{val:.{rounding_decimals}f}" for col, val in row.items() if val > 0),
            axis=1,
        )
        group_ids, _ = pd.factorize(signatures)
        n_groups = len(np.unique(group_ids))
        logger.info(
            "Composition grouping (rounded_composition, decimals=%d): %d samples -> %d unique groups.",
            rounding_decimals,
            len(wt_pct_df),
            n_groups,
        )
        return group_ids

    if strategy == "kmeans_clusters":
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        k = min(max(2, n_clusters), max(2, len(wt_pct_df) // 3))
        scaled = StandardScaler().fit_transform(wt_pct_df.fillna(0.0).to_numpy(dtype=float))
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        group_ids = km.fit_predict(scaled)
        logger.info(
            "Composition grouping (kmeans_clusters, k=%d): %d samples -> %d clusters.",
            k,
            len(wt_pct_df),
            len(np.unique(group_ids)),
        )
        return group_ids

    raise ValueError(
        f"Unknown group_strategy '{strategy}'. Choose 'rounded_composition' or 'kmeans_clusters'."
    )


def get_leak_free_splits(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    n_splits: int = 5,
    stratify_groups: bool = True,
    n_target_bins: int = 5,
    random_state: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) tuples with zero group overlap across folds."""
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    n_unique_groups = len(np.unique(groups))
    effective_splits = min(n_splits, n_unique_groups)
    if effective_splits < 2:
        raise ValueError(
            f"Need at least 2 distinct composition groups for CV; found {n_unique_groups}."
        )
    if effective_splits != n_splits:
        logger.warning(
            "Reducing n_splits from %d to %d to match unique composition groups.",
            n_splits,
            effective_splits,
        )

    if stratify_groups:
        # Bin continuous yield strength into quantiles for balanced fold distributions
        y_bins = pd.qcut(y, q=min(n_target_bins, len(y)), labels=False, duplicates="drop")
        splitter = StratifiedGroupKFold(
            n_splits=effective_splits,
            shuffle=True,
            random_state=random_state,
        )
        return splitter.split(X, y_bins, groups=groups)

    splitter = GroupKFold(n_splits=effective_splits)
    return splitter.split(X, y, groups=groups)


def audit_fold_leakage(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray,
    canonical_formulas: pd.Series,
    fold_num: int = 0,
) -> None:
    """Assert zero group ID overlap and zero exact composition overlap between train and test."""
    train_groups = set(groups[train_idx].tolist())
    test_groups = set(groups[test_idx].tolist())
    group_overlap = train_groups.intersection(test_groups)
    if group_overlap:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED in fold {fold_num}: "
            f"{len(group_overlap)} composition group(s) appear in both train and test!"
        )

    train_formulas = set(canonical_formulas.iloc[train_idx].astype(str).tolist())
    test_formulas = set(canonical_formulas.iloc[test_idx].astype(str).tolist())
    formula_overlap = train_formulas.intersection(test_formulas)
    if formula_overlap:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED in fold {fold_num}: "
            f"{len(formula_overlap)} exact formula(s) appear in both train and test!"
        )
