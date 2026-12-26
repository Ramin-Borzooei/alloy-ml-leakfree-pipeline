"""Unit tests for formula parsing, metallurgical featurization, and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import deduplicate_dataset, extract_composition_table
from src.featurizer import (
    build_feature_matrix,
    compute_physics_descriptors,
    compute_steel_metallurgy_descriptors,
    parse_formula,
)
from src.validation import audit_fold_leakage, build_composition_groups


def test_parse_formula_valid() -> None:
    parsed = parse_formula("Fe0.70Cr0.18Ni0.10C0.02")
    assert parsed == {"Fe": 0.70, "Cr": 0.18, "Ni": 0.10, "C": 0.02}


def test_parse_formula_invalid_raises() -> None:
    with pytest.raises(ValueError):
        parse_formula("Xx0.5Fe0.5")
    with pytest.raises(ValueError):
        parse_formula("")


def test_extract_composition_table_wt_pct() -> None:
    df = pd.DataFrame(
        {
            "C": [0.20, 0.40],
            "Mn": [1.00, 0.80],
            "Cr": [0.50, 1.20],
            "yield strength": [450.0, 680.0],
        }
    )
    at_frac, wt_pct, formulas = extract_composition_table(df, input_is_wt_pct=True)
    assert "Fe" in wt_pct.columns
    assert np.allclose(at_frac.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(wt_pct.sum(axis=1), 100.0, atol=1e-5)
    assert len(formulas) == 2


def test_physics_and_steel_descriptors() -> None:
    df = pd.DataFrame(
        {
            "formula": ["Fe0.98C0.01Mn0.01", "Fe0.70Cr0.18Ni0.10Mn0.02"],
            "yield strength": [420.0, 310.0],
        }
    )
    at_frac, wt_pct, _ = extract_composition_table(df, formula_col="formula")
    phys = compute_physics_descriptors(at_frac)
    steel = compute_steel_metallurgy_descriptors(wt_pct)
    X = build_feature_matrix(at_frac, wt_pct)

    assert phys["mixing_entropy_j_mol_k"].gt(0).all()
    assert phys["atomic_size_mismatch_pct"].ge(0).all()
    assert steel["CE_IIW_wt"].gt(0).all()
    assert X.shape[0] == 2
    assert X.shape[1] == wt_pct.shape[1] + phys.shape[1] + steel.shape[1]


def test_deduplicate_averages_identical_compositions() -> None:
    df = pd.DataFrame({"val": [1.0, 1.0, 2.0], "target": [400.0, 420.0, 600.0]})
    formulas = pd.Series(["Fe0.99C0.01", "Fe0.99C0.01", "Fe0.98C0.02"])
    cleaned, cleaned_f = deduplicate_dataset(df, formulas, target_col="target", strategy="mean")
    assert len(cleaned) == 2
    assert float(cleaned.loc[cleaned_f == "Fe0.99C0.01", "target"].iloc[0]) == pytest.approx(410.0)


def test_rounded_composition_grouping_and_leakage_audit() -> None:
    wt_pct = pd.DataFrame(
        {
            "Fe": [98.01, 98.04, 70.02, 70.03],
            "Cr": [1.01, 1.03, 18.01, 18.04],
            "Ni": [0.98, 0.96, 11.97, 11.96],
        }
    )
    groups = build_composition_groups(wt_pct, strategy="rounded_composition", rounding_decimals=1)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]

    formulas = pd.Series(["A1", "A2", "B1", "B2"])
    # Clean split should pass
    audit_fold_leakage(np.array([0, 1]), np.array([2, 3]), groups, formulas, fold_num=0)

    # Leaky split sharing group 0 must raise AssertionError
    with pytest.raises(AssertionError):
        audit_fold_leakage(np.array([0, 2]), np.array([1, 3]), groups, formulas, fold_num=0)
