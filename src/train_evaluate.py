"""Cross-validation benchmarking, leakage gap diagnostics, and publication plots."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from src.models import build_model_registry
from src.validation import audit_fold_leakage, get_leak_free_splits

logger = logging.getLogger(__name__)


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def evaluate_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    models: Dict[str, Any],
    scheme_name: str,
    groups: np.ndarray | None = None,
    canonical_formulas: pd.Series | None = None,
    audit_leakage: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Run CV across all models and return (summary_df, oof_predictions_dict)."""
    records: List[Dict[str, Any]] = []
    oof_preds: Dict[str, np.ndarray] = {}

    y_arr = y.to_numpy(dtype=float)

    for model_name, base_pipeline in models.items():
        fold_rmse, fold_mae, fold_r2 = [], [], []
        oof = np.full(shape=len(y_arr), fill_value=np.nan, dtype=float)

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            if audit_leakage and groups is not None and canonical_formulas is not None:
                audit_fold_leakage(tr_idx, te_idx, groups, canonical_formulas, fold_num=fold_idx)

            pipe = clone(base_pipeline)
            pipe.fit(X.iloc[tr_idx].to_numpy(dtype=float), y_arr[tr_idx])
            y_hat = pipe.predict(X.iloc[te_idx].to_numpy(dtype=float))
            oof[te_idx] = y_hat

            fold_rmse.append(root_mean_squared_error(y_arr[te_idx], y_hat))
            fold_mae.append(mean_absolute_error(y_arr[te_idx], y_hat))
            fold_r2.append(r2_score(y_arr[te_idx], y_hat))

        oof_rmse = float(root_mean_squared_error(y_arr, oof))
        oof_mae = float(mean_absolute_error(y_arr, oof))
        oof_r2 = float(r2_score(y_arr, oof))

        oof_preds[model_name] = oof
        records.append(
            {
                "model": model_name,
                "validation_scheme": scheme_name,
                "oof_rmse": oof_rmse,
                "oof_mae": oof_mae,
                "oof_r2": oof_r2,
                "fold_rmse_mean": float(np.mean(fold_rmse)),
                "fold_rmse_std": float(np.std(fold_rmse)),
                "fold_mae_mean": float(np.mean(fold_mae)),
                "fold_mae_std": float(np.std(fold_mae)),
                "fold_r2_mean": float(np.mean(fold_r2)),
                "fold_r2_std": float(np.std(fold_r2)),
            }
        )
        logger.info(
            "[%s] %-14s | OOF RMSE=%.2f | MAE=%.2f | R2=%.3f (fold R2=%.3f ± %.3f)",
            scheme_name,
            model_name,
            oof_rmse,
            oof_mae,
            oof_r2,
            np.mean(fold_r2),
            np.std(fold_r2),
        )

    summary_df = pd.DataFrame(records).sort_values("oof_rmse", ascending=True).reset_index(drop=True)
    return summary_df, oof_preds


def plot_cv_comparison(
    leak_free_df: pd.DataFrame,
    random_df: pd.DataFrame | None,
    output_path: Path,
    target_unit: str = "MPa",
    dpi: int = 300,
) -> None:
    """Plot RMSE and R2 comparison across models (leak-free vs optional random KFold)."""
    _apply_pub_style()
    order = leak_free_df["model"].tolist()
    lf = leak_free_df.set_index("model").loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(order))
    width = 0.36 if random_df is not None else 0.56

    if random_df is not None:
        rn = random_df.set_index("model").loc[order]
        axes[0].bar(x - width / 2, rn["oof_rmse"], width, label="Naive Random KFold", color="#94a3b8", edgecolor="#475569")
        axes[0].bar(x + width / 2, lf["oof_rmse"], width, label="Leak-Free Group CV", color="#0f766e", edgecolor="#134e4a")
        axes[1].bar(x - width / 2, rn["oof_r2"], width, label="Naive Random KFold", color="#94a3b8", edgecolor="#475569")
        axes[1].bar(x + width / 2, lf["oof_r2"], width, label="Leak-Free Group CV", color="#0f766e", edgecolor="#134e4a")
        axes[0].legend(frameon=True, fontsize=9)
    else:
        axes[0].bar(x, lf["oof_rmse"], width, color="#0f766e", edgecolor="#134e4a")
        axes[1].bar(x, lf["oof_r2"], width, color="#0f766e", edgecolor="#134e4a")

    axes[0].set_title("Cross-Validation Error (RMSE)")
    axes[0].set_ylabel(f"OOF RMSE ({target_unit})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(order, rotation=20, ha="right")
    axes[0].grid(axis="y")

    axes[1].set_title("Cross-Validation Fit ($R^2$)")
    axes[1].set_ylabel("OOF $R^2$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=20, ha="right")
    axes[1].axhline(0.0, color="#64748b", linewidth=0.9, linestyle="-")
    axes[1].grid(axis="y")

    fig.suptitle("Leak-Free Alloy ML Benchmark: Composition-Group CV vs. Random CV", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved CV comparison figure to %s", output_path)


def plot_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    scheme_name: str,
    output_path: Path,
    target_unit: str = "MPa",
    dpi: int = 300,
) -> None:
    """Create a publication-style out-of-fold parity plot (predicted vs experimental)."""
    _apply_pub_style()
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    lo = min(float(np.min(y_true)), float(np.min(y_pred))) * 0.95
    hi = max(float(np.max(y_true)), float(np.max(y_pred))) * 1.05

    fig, ax = plt.subplots(figsize=(6.0, 5.6))
    ax.scatter(y_true, y_pred, s=42, alpha=0.78, color="#0f766e", edgecolors="#134e4a", linewidths=0.5)
    ax.plot([lo, hi], [lo, hi], color="#dc2626", linestyle="--", linewidth=1.5, label="Ideal (y = x)")

    metrics_text = f"RMSE = {rmse:.1f} {target_unit}\nMAE  = {mae:.1f} {target_unit}\n$R^2$    = {r2:.3f}"
    ax.text(
        0.05,
        0.95,
        metrics_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Experimental Yield Strength ({target_unit})")
    ax.set_ylabel(f"Predicted Yield Strength ({target_unit})")
    ax.set_title(f"{model_name} Parity Plot\n({scheme_name})")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved parity plot to %s", output_path)


def run_benchmark(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    canonical_formulas: pd.Series,
    config: dict,
) -> Dict[str, Any]:
    """Execute leak-free CV benchmark (and optional random CV leakage gap audit)."""
    val_cfg = config["validation"]
    paths_cfg = config["paths"]
    target_unit = config["data"].get("target_unit", "MPa")
    random_state = int(config["project"].get("random_state", 42))
    dpi = int(config.get("interpretability", {}).get("dpi", 300))

    figures_dir = Path(paths_cfg.get("figures_dir", "figures"))
    results_dir = Path(paths_cfg.get("results_dir", "results"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    models = build_model_registry(config)

    scheme_name = (
        "StratifiedGroupKFold" if val_cfg.get("stratify_groups", True) else "GroupKFold"
    )
    lf_splits = list(
        get_leak_free_splits(
            X,
            y,
            groups=groups,
            n_splits=int(val_cfg.get("n_splits", 5)),
            stratify_groups=bool(val_cfg.get("stratify_groups", True)),
            n_target_bins=int(val_cfg.get("n_target_bins", 5)),
            random_state=random_state,
        )
    )

    leak_free_df, lf_oof = evaluate_models_cv(
        X=X,
        y=y,
        splits=lf_splits,
        models=models,
        scheme_name=scheme_name,
        groups=groups,
        canonical_formulas=canonical_formulas,
        audit_leakage=True,
    )

    random_df = None
    if val_cfg.get("compare_with_random_cv", True):
        kf = KFold(
            n_splits=len(lf_splits),
            shuffle=True,
            random_state=random_state,
        )
        rn_splits = list(kf.split(X, y))
        random_df, _ = evaluate_models_cv(
            X=X,
            y=y,
            splits=rn_splits,
            models=models,
            scheme_name="Naive Random KFold",
            audit_leakage=False,
        )

        # Quantify optimistic leakage gap (Group CV minus Random CV)
        gap_df = leak_free_df[["model", "oof_rmse", "oof_mae", "oof_r2"]].merge(
            random_df[["model", "oof_rmse", "oof_mae", "oof_r2"]],
            on="model",
            suffixes=("_leak_free", "_random"),
        )
        gap_df["rmse_inflation_pct"] = (
            (gap_df["oof_rmse_leak_free"] - gap_df["oof_rmse_random"])
            / np.where(gap_df["oof_rmse_random"] > 0, gap_df["oof_rmse_random"], 1.0)
            * 100.0
        )
        gap_df["r2_drop"] = gap_df["oof_r2_random"] - gap_df["oof_r2_leak_free"]
        gap_df.to_csv(results_dir / "leakage_gap_report.csv", index=False)
        logger.info("Saved leakage gap report to %s", results_dir / "leakage_gap_report.csv")

    # Save full metrics summary
    all_summary = pd.concat([leak_free_df, random_df], ignore_index=True) if random_df is not None else leak_free_df
    all_summary.to_csv(results_dir / "cv_metrics_summary.csv", index=False)
    with open(results_dir / "cv_metrics_summary.json", "w", encoding="utf-8") as fh:
        json.dump(all_summary.to_dict(orient="records"), fh, indent=2)

    # Generate diagnostic figures
    best_model_name = str(leak_free_df.iloc[0]["model"])
    plot_cv_comparison(
        leak_free_df=leak_free_df,
        random_df=random_df,
        output_path=figures_dir / "cv_comparison.png",
        target_unit=target_unit,
        dpi=dpi,
    )
    plot_parity(
        y_true=y.to_numpy(dtype=float),
        y_pred=lf_oof[best_model_name],
        model_name=best_model_name,
        scheme_name=f"Leak-Free {scheme_name}",
        output_path=figures_dir / "parity_best_model.png",
        target_unit=target_unit,
        dpi=dpi,
    )

    return {
        "leak_free_df": leak_free_df,
        "random_df": random_df,
        "best_model_name": best_model_name,
        "models": models,
    }
