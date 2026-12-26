"""Metallurgical and physics-informed composition feature engineering.

Computes Hume-Rothery, electronic, thermodynamic, and steel-specific
metallurgical descriptors directly from elemental atomic fractions and wt.%.
No external API calls or internet access required.
"""

from __future__ import annotations

import re
from typing import Dict

import numpy as np
import pandas as pd

# Universal gas constant in J/(mol*K)
R_GAS = 8.314462618

# Curated elemental properties for steels and engineering alloys.
# Sources: CRC Handbook / Pymatgen reference tables.
# Units:
#   atomic_mass: g/mol
#   radius_pm: empirical/metallic atomic radius (pm)
#   electronegativity: Pauling scale
#   vec: valence electron concentration (total s + p + d valence electrons)
#   melting_point_k: K
#   density_g_cm3: g/cm^3
ELEMENT_PROPERTIES: Dict[str, Dict[str, float]] = {
    "H":  {"atomic_mass": 1.008,  "radius_pm": 37.0,  "electronegativity": 2.20, "vec": 1.0,  "melting_point_k": 14.0,   "density_g_cm3": 0.00009},
    "B":  {"atomic_mass": 10.811, "radius_pm": 85.0,  "electronegativity": 2.04, "vec": 3.0,  "melting_point_k": 2349.0, "density_g_cm3": 2.34},
    "C":  {"atomic_mass": 12.011, "radius_pm": 77.0,  "electronegativity": 2.55, "vec": 4.0,  "melting_point_k": 3823.0, "density_g_cm3": 2.267},
    "N":  {"atomic_mass": 14.007, "radius_pm": 71.0,  "electronegativity": 3.04, "vec": 5.0,  "melting_point_k": 63.15,  "density_g_cm3": 0.00125},
    "O":  {"atomic_mass": 15.999, "radius_pm": 66.0,  "electronegativity": 3.44, "vec": 6.0,  "melting_point_k": 54.36,  "density_g_cm3": 0.00143},
    "Mg": {"atomic_mass": 24.305, "radius_pm": 160.0, "electronegativity": 1.31, "vec": 2.0,  "melting_point_k": 923.0,  "density_g_cm3": 1.738},
    "Al": {"atomic_mass": 26.982, "radius_pm": 143.0, "electronegativity": 1.61, "vec": 3.0,  "melting_point_k": 933.5,  "density_g_cm3": 2.70},
    "Si": {"atomic_mass": 28.085, "radius_pm": 118.0, "electronegativity": 1.90, "vec": 4.0,  "melting_point_k": 1687.0, "density_g_cm3": 2.33},
    "P":  {"atomic_mass": 30.974, "radius_pm": 110.0, "electronegativity": 2.19, "vec": 5.0,  "melting_point_k": 317.3,  "density_g_cm3": 1.82},
    "S":  {"atomic_mass": 32.060, "radius_pm": 103.0, "electronegativity": 2.58, "vec": 6.0,  "melting_point_k": 388.4,  "density_g_cm3": 2.07},
    "Ti": {"atomic_mass": 47.867, "radius_pm": 147.0, "electronegativity": 1.54, "vec": 4.0,  "melting_point_k": 1941.0, "density_g_cm3": 4.506},
    "V":  {"atomic_mass": 50.942, "radius_pm": 134.0, "electronegativity": 1.63, "vec": 5.0,  "melting_point_k": 2183.0, "density_g_cm3": 6.11},
    "Cr": {"atomic_mass": 51.996, "radius_pm": 128.0, "electronegativity": 1.66, "vec": 6.0,  "melting_point_k": 2180.0, "density_g_cm3": 7.19},
    "Mn": {"atomic_mass": 54.938, "radius_pm": 127.0, "electronegativity": 1.55, "vec": 7.0,  "melting_point_k": 1519.0, "density_g_cm3": 7.21},
    "Fe": {"atomic_mass": 55.845, "radius_pm": 126.0, "electronegativity": 1.83, "vec": 8.0,  "melting_point_k": 1811.0, "density_g_cm3": 7.874},
    "Co": {"atomic_mass": 58.933, "radius_pm": 125.0, "electronegativity": 1.88, "vec": 9.0,  "melting_point_k": 1768.0, "density_g_cm3": 8.90},
    "Ni": {"atomic_mass": 58.693, "radius_pm": 124.0, "electronegativity": 1.91, "vec": 10.0, "melting_point_k": 1728.0, "density_g_cm3": 8.908},
    "Cu": {"atomic_mass": 63.546, "radius_pm": 128.0, "electronegativity": 1.90, "vec": 11.0, "melting_point_k": 1357.8, "density_g_cm3": 8.96},
    "Zn": {"atomic_mass": 65.380, "radius_pm": 134.0, "electronegativity": 1.65, "vec": 12.0, "melting_point_k": 692.7,  "density_g_cm3": 7.14},
    "Zr": {"atomic_mass": 91.224, "radius_pm": 160.0, "electronegativity": 1.33, "vec": 4.0,  "melting_point_k": 2128.0, "density_g_cm3": 6.52},
    "Nb": {"atomic_mass": 92.906, "radius_pm": 146.0, "electronegativity": 1.60, "vec": 5.0,  "melting_point_k": 2750.0, "density_g_cm3": 8.57},
    "Mo": {"atomic_mass": 95.950, "radius_pm": 139.0, "electronegativity": 2.16, "vec": 6.0,  "melting_point_k": 2896.0, "density_g_cm3": 10.28},
    "Sn": {"atomic_mass": 118.71, "radius_pm": 145.0, "electronegativity": 1.96, "vec": 4.0,  "melting_point_k": 505.1,  "density_g_cm3": 7.265},
    "Hf": {"atomic_mass": 178.49, "radius_pm": 159.0, "electronegativity": 1.30, "vec": 4.0,  "melting_point_k": 2506.0, "density_g_cm3": 13.31},
    "Ta": {"atomic_mass": 180.95, "radius_pm": 146.0, "electronegativity": 1.50, "vec": 5.0,  "melting_point_k": 3290.0, "density_g_cm3": 16.69},
    "W":  {"atomic_mass": 183.84, "radius_pm": 139.0, "electronegativity": 2.36, "vec": 6.0,  "melting_point_k": 3695.0, "density_g_cm3": 19.25},
}

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)?")


def parse_formula(formula: str) -> Dict[str, float]:
    """Parse a chemical formula string into a dict of {element: stoichiometry}.

    Example:
        >>> parse_formula("Fe0.62C0.01Mn0.02")
        {'Fe': 0.62, 'C': 0.01, 'Mn': 0.02}
    """
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError(f"Invalid chemical formula: {formula!r}")

    clean = formula.strip().replace(" ", "")
    counts: Dict[str, float] = {}
    matched_len = 0

    for match in _FORMULA_TOKEN_RE.finditer(clean):
        elem, num_str = match.group(1), match.group(2)
        if elem not in ELEMENT_PROPERTIES:
            raise ValueError(f"Element '{elem}' in formula '{formula}' is not in ELEMENT_PROPERTIES.")
        val = float(num_str) if num_str else 1.0
        counts[elem] = counts.get(elem, 0.0) + val
        matched_len += len(match.group(0))

    if matched_len != len(clean) or not counts:
        raise ValueError(f"Could not cleanly parse formula: '{formula}'")

    return counts


def compute_physics_descriptors(at_frac_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Hume-Rothery, electronic, and thermodynamic descriptors from atomic fractions."""
    elements = list(at_frac_df.columns)
    c = at_frac_df.to_numpy(dtype=float)

    radii = np.array([ELEMENT_PROPERTIES[el]["radius_pm"] for el in elements])
    eneg = np.array([ELEMENT_PROPERTIES[el]["electronegativity"] for el in elements])
    vec = np.array([ELEMENT_PROPERTIES[el]["vec"] for el in elements])
    tm = np.array([ELEMENT_PROPERTIES[el]["melting_point_k"] for el in elements])
    density = np.array([ELEMENT_PROPERTIES[el]["density_g_cm3"] for el in elements])

    # Weighted averages (rule of mixtures)
    r_bar = c @ radii
    chi_bar = c @ eneg
    vec_bar = c @ vec
    tm_bar = c @ tm
    rho_bar = c @ density

    # Mismatch / dispersion descriptors
    r_safe = np.where(r_bar[:, None] > 0, r_bar[:, None], 1.0)
    delta_r = 100.0 * np.sqrt(np.sum(c * ((1.0 - radii[None, :] / r_safe) ** 2), axis=1))
    delta_chi = np.sqrt(np.sum(c * ((eneg[None, :] - chi_bar[:, None]) ** 2), axis=1))
    std_vec = np.sqrt(np.sum(c * ((vec[None, :] - vec_bar[:, None]) ** 2), axis=1))
    std_tm = np.sqrt(np.sum(c * ((tm[None, :] - tm_bar[:, None]) ** 2), axis=1))

    # Configurational mixing entropy: -R * sum(c_i * ln(c_i)) [J/(mol*K)]
    with np.errstate(divide="ignore", invalid="ignore"):
        c_ln_c = np.where(c > 0, c * np.log(c), 0.0)
    s_mix = -R_GAS * np.sum(c_ln_c, axis=1)

    # Active element count
    n_elements = np.sum(c > 1e-6, axis=1).astype(float)

    return pd.DataFrame(
        {
            "mean_atomic_radius_pm": r_bar,
            "atomic_size_mismatch_pct": delta_r,
            "mean_electronegativity": chi_bar,
            "electronegativity_mismatch": delta_chi,
            "mean_vec": vec_bar,
            "std_vec": std_vec,
            "mean_melting_point_k": tm_bar,
            "std_melting_point_k": std_tm,
            "mixing_entropy_j_mol_k": s_mix,
            "mean_density_g_cm3": rho_bar,
            "n_elements": n_elements,
        },
        index=at_frac_df.index,
    )


def compute_steel_metallurgy_descriptors(wt_pct_df: pd.DataFrame) -> pd.DataFrame:
    """Compute classic steel metallurgy equivalents from elemental wt.%."""
    def col(el: str) -> pd.Series:
        if el in wt_pct_df.columns:
            return wt_pct_df[el].astype(float)
        return pd.Series(0.0, index=wt_pct_df.index, dtype=float)

    c_wt = col("C")
    mn_wt = col("Mn")
    si_wt = col("Si")
    cr_wt = col("Cr")
    ni_wt = col("Ni")
    mo_wt = col("Mo")
    v_wt = col("V")
    n_wt = col("N")
    nb_wt = col("Nb")
    w_wt = col("W")
    ti_wt = col("Ti")
    cu_wt = col("Cu")
    fe_wt = col("Fe")

    # IIW Carbon Equivalent (wt.%)
    ce_iiw = c_wt + mn_wt / 6.0 + (cr_wt + mo_wt + v_wt) / 5.0 + (ni_wt + cu_wt) / 15.0

    # Schaeffler-style Chromium and Nickel Equivalents (wt.%)
    cr_eq = cr_wt + mo_wt + 1.5 * si_wt + 0.5 * nb_wt + 2.0 * ti_wt
    ni_eq = ni_wt + 30.0 * (c_wt + n_wt) + 0.5 * mn_wt

    # Functional alloying sums
    interstitial_wt = c_wt + n_wt
    carbide_formers_wt = cr_wt + mo_wt + v_wt + nb_wt + w_wt + ti_wt
    total_alloy_wt = (100.0 - fe_wt).clip(lower=0.0)
    cr_ni_ratio = cr_eq / np.where(ni_eq > 0.1, ni_eq, 0.1)

    return pd.DataFrame(
        {
            "CE_IIW_wt": ce_iiw,
            "Cr_eq_wt": cr_eq,
            "Ni_eq_wt": ni_eq,
            "Cr_Ni_eq_ratio": cr_ni_ratio,
            "interstitial_wt": interstitial_wt,
            "carbide_formers_wt": carbide_formers_wt,
            "total_alloy_wt": total_alloy_wt,
        },
        index=wt_pct_df.index,
    )


def build_feature_matrix(
    at_frac_df: pd.DataFrame,
    wt_pct_df: pd.DataFrame,
    include_raw_elements: bool = True,
    include_physics_descriptors: bool = True,
    include_steel_metallurgy: bool = True,
) -> pd.DataFrame:
    """Assemble the complete deterministic feature matrix for ML training."""
    blocks = []

    if include_raw_elements:
        blocks.append(wt_pct_df.add_suffix("_wt_pct"))

    if include_physics_descriptors:
        blocks.append(compute_physics_descriptors(at_frac_df))

    if include_steel_metallurgy:
        blocks.append(compute_steel_metallurgy_descriptors(wt_pct_df))

    if not blocks:
        raise ValueError("At least one feature group must be enabled in config.")

    X = pd.concat(blocks, axis=1)
    # Replace any unexpected inf values with NaN (imputed inside CV pipeline)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X
