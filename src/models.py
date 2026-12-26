"""Fold-isolated regression pipelines comparing simple baselines to GBDT ensembles.

All preprocessing (imputation, variance thresholding, correlation pruning, scaling)
is encapsulated inside scikit-learn `Pipeline` objects so zero statistics leak
from validation/test folds into training.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop redundant collinear features fit strictly on the training fold."""

    def __init__(self, threshold: Optional[float] = 0.98) -> None:
        self.threshold = threshold
        self.keep_indices_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "CorrelationFilter":
        arr = np.asarray(X, dtype=float)
        n_features = arr.shape[1]
        if self.threshold is None or n_features <= 1:
            self.keep_indices_ = np.arange(n_features)
            return self

        corr = np.abs(np.corrcoef(arr, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        to_drop = set()
        for i in range(n_features):
            if i in to_drop:
                continue
            for j in range(i + 1, n_features):
                if corr[i, j] > self.threshold:
                    to_drop.add(j)

        self.keep_indices_ = np.array([idx for idx in range(n_features) if idx not in to_drop], dtype=int)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if self.keep_indices_ is None:
            raise RuntimeError("CorrelationFilter must be fitted before transform().")
        return arr[:, self.keep_indices_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if self.keep_indices_ is None:
            raise RuntimeError("CorrelationFilter must be fitted before get_support().")
        return self.keep_indices_


def _make_preprocessing_steps(
    scale: bool,
    variance_threshold: float,
    correlation_threshold: Optional[float],
) -> List[tuple]:
    steps: List[tuple] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=variance_threshold)),
        ("corr_filter", CorrelationFilter(threshold=correlation_threshold)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


def get_selected_feature_names(pipeline: Pipeline, input_feature_names: List[str]) -> List[str]:
    """Trace surviving feature names through VarianceThreshold and CorrelationFilter."""
    names = np.array(input_feature_names, dtype=object)

    if "variance" in pipeline.named_steps:
        mask = pipeline.named_steps["variance"].get_support()
        names = names[mask]

    if "corr_filter" in pipeline.named_steps:
        idx = pipeline.named_steps["corr_filter"].get_support()
        names = names[idx]

    return names.tolist()


def build_model_registry(config: dict) -> Dict[str, Pipeline]:
    """Construct dictionary of leak-free scikit-learn Pipelines based on config."""
    models_cfg = config.get("models", {})
    feat_cfg = config.get("features", {})
    random_state = int(config.get("project", {}).get("random_state", 42))
    var_thr = float(feat_cfg.get("variance_threshold", 0.0))
    corr_thr = feat_cfg.get("correlation_threshold", 0.98)
    if corr_thr is not None:
        corr_thr = float(corr_thr)

    registry: Dict[str, Pipeline] = {}

    if models_cfg.get("run_dummy", True):
        registry["Dummy (Mean)"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyRegressor(strategy="mean")),
            ]
        )

    if models_cfg.get("run_ridge", True):
        ridge_params = models_cfg.get("ridge", {})
        registry["Ridge"] = Pipeline(
            _make_preprocessing_steps(scale=True, variance_threshold=var_thr, correlation_threshold=corr_thr)
            + [("model", Ridge(alpha=float(ridge_params.get("alpha", 1.0))))]
        )

    if models_cfg.get("run_random_forest", True):
        rf_params = dict(models_cfg.get("random_forest", {}))
        rf_params.setdefault("random_state", random_state)
        registry["RandomForest"] = Pipeline(
            _make_preprocessing_steps(scale=False, variance_threshold=var_thr, correlation_threshold=corr_thr)
            + [("model", RandomForestRegressor(**rf_params))]
        )

    if models_cfg.get("run_xgboost", True):
        try:
            from xgboost import XGBRegressor

            xgb_params = dict(models_cfg.get("xgboost", {}))
            xgb_params.setdefault("random_state", random_state)
            xgb_params.setdefault("objective", "reg:squarederror")
            registry["XGBoost"] = Pipeline(
                _make_preprocessing_steps(scale=False, variance_threshold=var_thr, correlation_threshold=corr_thr)
                + [("model", XGBRegressor(**xgb_params))]
            )
        except ImportError:
            logger.warning("xgboost is not installed; skipping XGBoost. Install with `pip install xgboost`.")

    if models_cfg.get("run_lightgbm", True):
        try:
            from lightgbm import LGBMRegressor

            lgb_params = dict(models_cfg.get("lightgbm", {}))
            lgb_params.setdefault("random_state", random_state)
            registry["LightGBM"] = Pipeline(
                _make_preprocessing_steps(scale=False, variance_threshold=var_thr, correlation_threshold=corr_thr)
                + [("model", LGBMRegressor(**lgb_params))]
            )
        except ImportError:
            logger.warning("lightgbm is not installed; skipping LightGBM. Install with `pip install lightgbm`.")

    if not registry:
        raise RuntimeError("No models enabled or available in build_model_registry().")

    return registry
