"""Publication-style SHAP interpretability module for alloy property models.

Generates:
  1. `figures/shap_importance_bar.png` — Global mean(|SHAP|) feature importance.
  2. `figures/shap_beeswarm.png`       — SHAP summary beeswarm plot showing directionality.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.models import get_selected_feature_names

logger = logging.getLogger(__name__)

_TREE_MODEL_PRIORITY = ("XGBoost", "LightGBM", "RandomForest")


def _select_model_for_shap(
    models: Dict[str, object],
    leak_free_df: pd.DataFrame,
    requested: str = "auto",
) -> str:
    """Pick the best tree-based model from leak-free CV for exact TreeExplainer SHAP."""
    if requested != "auto":
        if requested not in models:
            raise ValueError(f"Requested SHAP model '{requested}' not in available models: {list(models.keys())}")
        return requested

    for candidate in leak_free_df["model"].tolist():
        if candidate in _TREE_MODEL_PRIORITY and candidate in models:
            return candidate

    return str(leak_free_df.iloc[0]["model"])


def run_shap_analysis(
    X: pd.DataFrame,
    y: pd.Series,
    models: Dict[str, object],
    leak_free_df: pd.DataFrame,
    config: dict,
) -> None:
    """Fit the selected model on full data and save publication-quality SHAP plots."""
    interp_cfg = config.get("interpretability", {})
    if not interp_cfg.get("enabled", True):
        logger.info("SHAP analysis disabled in config.")
        return

    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed; skipping SHAP plots. Install with `pip install shap`.")
        return

    figures_dir = Path(config.get("paths", {}).get("figures_dir", "figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    max_display = int(interp_cfg.get("max_display", 15))
    dpi = int(interp_cfg.get("dpi", 300))

    model_name = _select_model_for_shap(
        models=models,
        leak_free_df=leak_free_df,
        requested=interp_cfg.get("target_model", "auto"),
    )
    logger.info("Computing SHAP explanations for model: %s", model_name)

    pipe = clone(models[model_name])
    pipe.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))

    # Transform X through the pipeline's preprocessing steps (without the final estimator)
    preprocess_pipe = pipe[:-1]
    estimator = pipe.named_steps["model"]
    X_trans = preprocess_pipe.transform(X.to_numpy(dtype=float))
    feat_names = get_selected_feature_names(pipe, list(X.columns))
    X_trans_df = pd.DataFrame(X_trans, columns=feat_names)

    # Use TreeExplainer for tree models; fallback to generic Explainer otherwise
    if model_name in _TREE_MODEL_PRIORITY:
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer(X_trans_df)
    else:
        explainer = shap.Explainer(estimator, X_trans_df)
        shap_values = explainer(X_trans_df)

    # 1. Global Mean |SHAP| Importance Bar Plot
    plt.figure(figsize=(8.0, 5.8))
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.title(f"Global Feature Importance — Mean |SHAP| ({model_name})", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Mean |SHAP value| (impact on predicted yield strength, MPa)")
    plt.tight_layout()
    bar_path = figures_dir / "shap_importance_bar.png"
    plt.savefig(bar_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP importance bar plot to %s", bar_path)

    # 2. Beeswarm Summary Plot
    plt.figure(figsize=(8.5, 6.2))
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.title(f"SHAP Summary Beeswarm ({model_name})", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("SHAP value (impact on predicted yield strength, MPa)")
    plt.tight_layout()
    beeswarm_path = figures_dir / "shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP beeswarm plot to %s", beeswarm_path)

    # Export numeric mean |SHAP| ranking table
    results_dir = Path(config.get("paths", {}).get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    ranking_df = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    ranking_path = results_dir / "shap_feature_importance.csv"
    ranking_df.to_csv(ranking_path, index=False)
    logger.info("Saved SHAP feature importance table to %s", ranking_path)
