"""CLI entry point for the Leak-Free Alloy Property Prediction ML Pipeline.

Examples:
    python run_pipeline.py
    python run_pipeline.py --config configs/config.yaml --data-path data/steel_strength.csv
    python run_pipeline.py --skip-shap
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from src.data_loader import load_alloy_dataset
from src.featurizer import build_feature_matrix
from src.interpret import run_shap_analysis
from src.train_evaluate import run_benchmark
from src.validation import build_composition_groups


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Leak-Free Alloy Property Prediction ML Pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional path to a local public alloy CSV (overrides config data.source).",
    )
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip SHAP interpretability plotting for a faster run.",
    )
    return parser.parse_args()


def main() -> None:
    _configure_logging()
    args = parse_args()
    logger = logging.getLogger("run_pipeline")

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    logger.info("Starting %s", config.get("project", {}).get("name", "alloy-ml-leakfree-pipeline"))

    # 1. Load & deduplicate public alloy benchmark data
    at_frac_df, wt_pct_df, y, canonical_formulas = load_alloy_dataset(
        config=config,
        data_path_override=args.data_path,
    )

    # 2. Engineer metallurgical & physics-informed descriptors
    feat_cfg = config.get("features", {})
    X = build_feature_matrix(
        at_frac_df=at_frac_df,
        wt_pct_df=wt_pct_df,
        include_raw_elements=bool(feat_cfg.get("include_raw_elements", True)),
        include_physics_descriptors=bool(feat_cfg.get("include_physics_descriptors", True)),
        include_steel_metallurgy=bool(feat_cfg.get("include_steel_metallurgy", True)),
    )
    logger.info("Feature matrix built: %d alloys x %d features.", X.shape[0], X.shape[1])

    # 3. Build leak-free composition groups
    val_cfg = config.get("validation", {})
    groups = build_composition_groups(
        wt_pct_df=wt_pct_df,
        strategy=val_cfg.get("group_strategy", "rounded_composition"),
        rounding_decimals=int(val_cfg.get("rounding_decimals", 1)),
        n_clusters=int(val_cfg.get("n_clusters", 25)),
        random_state=int(config.get("project", {}).get("random_state", 42)),
    )

    # 4. Run leak-free CV benchmark (+ optional naive random CV leakage gap comparison)
    results = run_benchmark(
        X=X,
        y=y,
        groups=groups,
        canonical_formulas=canonical_formulas,
        config=config,
    )

    # 5. Run SHAP interpretability analysis
    if not args.skip_shap:
        run_shap_analysis(
            X=X,
            y=y,
            models=results["models"],
            leak_free_df=results["leak_free_df"],
            config=config,
        )
    else:
        logger.info("Skipping SHAP analysis (--skip-shap).")

    logger.info(
        "Pipeline complete. Best leak-free model: %s | Outputs saved in '%s/' and '%s/'.",
        results["best_model_name"],
        config.get("paths", {}).get("results_dir", "results"),
        config.get("paths", {}).get("figures_dir", "figures"),
    )


if __name__ == "__main__":
    main()
