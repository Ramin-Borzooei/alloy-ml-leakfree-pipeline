# Leak-Free Alloy Property Prediction ML Pipeline

A modular, reproducible machine learning pipeline for predicting experimental alloy mechanical properties (default benchmark: **`matbench_steels`** yield strength, MPa) with **composition-group cross-validation**, **physics-informed metallurgical descriptors**, **baseline-to-GBDT benchmarking**, and **SHAP interpretability**.

> **Scope & Data Policy:** This project uses **strictly public benchmark data** (`matbench_steels`, 312 de-duplicated experimental steel compositions with measured yield strength in MPa, curated from Citrine Informatics / Matbench v0.1). No proprietary or unpublished datasets are included.

---

## Why This Pipeline Exists (Avoiding Materials ML Data Leakage)

A recurring issue in published materials informatics papers is **inflated cross-validation accuracy** caused by subtle data leakage:

1. **Compositional Leakage (Random Splits):** Alloy datasets often contain families of near-identical compositions (e.g., slight Fe/Cr/C adjustments around a commercial grade). Standard random `KFold` splits scatter these near-duplicates across both train and test folds, letting tree models effectively memorize local neighborhoods rather than generalize to unseen alloy families.
2. **Preprocessing Leakage:** Applying `StandardScaler`, imputation, or correlation-based feature selection to the full dataset *before* splitting leaks validation statistics into training.
3. **Unbenchmarked Complexity:** Reporting XGBoost or neural network scores without comparing against simple baselines (`DummyRegressor`, `Ridge`) makes it impossible to verify whether added complexity is justified on small experimental datasets ($N \approx 300$).

### How This Repository Fixes It
- **Composition-Group Splitting (`src/validation.py`):** Evaluates models using `GroupKFold` or `StratifiedGroupKFold` grouped by rounded alloy composition signatures (or optional `KMeans` composition-family clusters).
- **Explicit Leakage Audit:** Every split verifies **zero overlap** of exact formulas and group IDs between train and test folds via `audit_fold_leakage()`.
- **Leakage Gap Quantification:** Runs naive random `KFold` alongside leak-free `GroupKFold`/`StratifiedGroupKFold` so you can directly inspect the optimistic inflation ($\Delta R^2$, $\Delta \text{RMSE}$).
- **Fold-Isolated Pipelines (`src/models.py`):** All imputation, scaling, variance thresholding, and correlation pruning live inside scikit-learn `Pipeline` objects fit strictly on each training fold.

---

## Public Benchmark Dataset

| Property | Value |
| :--- | :--- |
| **Benchmark Name** | `matbench_steels` (Matbench v0.1) |
| **Source** | Citrine Informatics / Figshare (`Steel Strength Data`, Hacking Materials) |
| **Task** | Regression (Composition $\rightarrow$ Yield Strength) |
| **Samples** | 312 experimental steel alloys |
| **Target (Unit)** | `yield strength` (MPa) |
| **Benchmark MAD** | ~229.37 MPa (mean absolute deviation baseline) |

*Note:* The pipeline also supports any public alloy CSV (e.g., the Kaggle Steel Strength dataset) via `data.source: "csv"` in `configs/config.yaml`.

### Citation
If you use `matbench_steels`, please cite:
- Dunn, A., Wang, Q., Ganose, A., Dopp, D., & Jain, A. (2020). Benchmarking materials property prediction methods: the Matbench test set and Automatminer reference algorithm. *npj Computational Materials*, 6, 138.

---

## Methodology & Feature Engineering

### 1. Metallurgical & Physics-Informed Descriptors (`src/featurizer.py`)
Chemical formulas or elemental weight percentages are converted to normalized atomic fractions ($c_i$) and enriched with classic Hume-Rothery and steel metallurgy descriptors:
- **Atomic & Electronic:** Weighted atomic radius ($\bar{r}$), atomic size mismatch ($\delta$), mean Pauling electronegativity ($\bar{\chi}$), electronegativity mismatch ($\Delta\chi$), Valence Electron Concentration ($\text{VEC}$).
- **Thermodynamic & Physical:** Rule-of-mixtures melting temperature ($T_m$), configurational mixing entropy ($\Delta S_{\text{mix}} = -R \sum c_i \ln c_i$), weighted density ($\bar{\rho}$).
- **Steel-Specific Metallurgy:**
  - Carbon Equivalent (IIW formula): $\text{CE}_{\text{IIW}} = C + \frac{Mn}{6} + \frac{Cr + Mo + V}{5} + \frac{Ni + Cu}{15}$ (in wt.%)
  - Schaeffler-style Chromium Equivalent ($\text{Cr}_{eq}$) & Nickel Equivalent ($\text{Ni}_{eq}$)
  - Total alloying fraction ($1 - c_{\text{Fe}}$), interstitial fraction ($c_C + c_N$), carbide-former sum ($\text{Cr}, \text{Mo}, \text{V}, \text{Nb}, \text{W}, \text{Ti}$).

### 2. Models Benchmarked (`src/models.py`)
- **Baselines:** `DummyRegressor` (mean), `Ridge` (L2-regularized linear regression with `StandardScaler`)
- **Tree Ensembles:** `RandomForestRegressor`, `XGBRegressor` (XGBoost), `LGBMRegressor` (LightGBM)

### 3. Metrics & Interpretability (`src/train_evaluate.py`, `src/interpret.py`)
- **Quantitative Metrics:** Out-of-fold RMSE (MPa), MAE (MPa), and $R^2$ (reported as fold mean $\pm$ std and pooled out-of-fold metrics).
- **SHAP Analysis:** Generates publication-style mean $|\text{SHAP}|$ importance bar charts and beeswarm summary plots saved to `figures/`.

---

## Repository Structure

```text
alloy-ml-leakfree-pipeline/
├── configs/
│   └── config.yaml            # Central experiment configuration
├── data/
│   └── .gitkeep               # Local cached/downloaded CSVs (git-ignored)
├── figures/
│   └── .gitkeep               # Saved parity, CV comparison, and SHAP plots
├── results/
│   └── .gitkeep               # Exported CSV/JSON metrics tables
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Matbench loader & local CSV auto-parser
│   ├── featurizer.py          # Formula parser + physics/metallurgy descriptors
│   ├── validation.py          # GroupKFold/StratifiedGroupKFold + leakage audit
│   ├── models.py              # Baseline & GBDT scikit-learn Pipelines
│   ├── train_evaluate.py      # End-to-end CV benchmark & diagnostic plots
│   └── interpret.py           # SHAP global importance & beeswarm plots
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py       # Unit tests for featurizer & zero-leakage splits
├── run_pipeline.py            # CLI entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart (Local Execution)

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/Ramin-Borzooei/alloy-ml-leakfree-pipeline.git
cd alloy-ml-leakfree-pipeline

python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest -v
```

### 3. Run the Full Leak-Free Pipeline
```bash
# Default: downloads matbench_steels via matminer and caches it in data/
python run_pipeline.py

# Or run with a local public CSV (e.g., Kaggle steel_strength.csv)
python run_pipeline.py --data-path data/steel_strength.csv

# Skip SHAP plots for a fast dry run
python run_pipeline.py --skip-shap
```

### 4. Inspect Outputs
- **Metrics table:** `results/cv_metrics_summary.csv` and `results/cv_metrics_summary.json`
- **Leakage gap report:** `results/leakage_gap_report.csv`
- **Figures:**
  - `figures/cv_comparison.png` (Random KFold vs. Leak-Free GroupKFold)
  - `figures/parity_best_model.png` (Predicted vs. Experimental Yield Strength)
  - `figures/shap_importance_bar.png`
  - `figures/shap_beeswarm.png`

---

## Benchmark Results (`matbench_steels`)

Evaluated on **312 unique experimental steel alloys** (32 engineered features; 303 unique composition groups at `rounding_decimals=1`) using **5-fold Leak-Free StratifiedGroupKFold** with fold-isolated preprocessing (`audit_fold_leakage` verified 0 overlap):

| Model | Validation Scheme | OOF RMSE (MPa) | OOF MAE (MPa) | OOF $R^2$ | Fold $R^2$ (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LightGBM** | Leak-Free StratifiedGroupKFold | **136.13** | **96.65** | **0.796** | **0.796 ± 0.026** |
| **XGBoost** | Leak-Free StratifiedGroupKFold | 137.83 | 97.29 | 0.791 | 0.790 ± 0.040 |
| **RandomForest** | Leak-Free StratifiedGroupKFold | 153.56 | 103.22 | 0.740 | 0.739 ± 0.087 |
| **Ridge** | Leak-Free StratifiedGroupKFold | 244.44 | 161.12 | 0.342 | 0.347 ± 0.305 |
| **Dummy (Mean)** | Leak-Free StratifiedGroupKFold | 301.46 | 229.44 | -0.000 | -0.001 ± 0.001 |

### Leakage Gap & Diagnostic Takeaways
- **Random vs. Composition-Group CV:** Under naive random `KFold`, **RandomForest** exhibits **+7.85% RMSE inflation** (142.38 → 153.56 MPa, $\Delta R^2 = 0.036$) and **Ridge** exhibits **+3.93% RMSE inflation** (235.20 → 244.44 MPa, $\Delta R^2 = 0.049$) when evaluated leak-free. For **LightGBM**, target stratification across folds substantially reduces fold-to-fold variance (`fold R² std` drops from `0.078` in random KFold to `0.026` in StratifiedGroupKFold).
- **Physics-Consistent SHAP Interpretability (LightGBM):** Top global drivers of yield strength are **`Ti_wt_pct`** (82.95 MPa mean |SHAP|, reflecting $\eta\text{-Ni}_3\text{Ti}$ precipitation strengthening in maraging steels), **`C_wt_pct`** (34.34 MPa), **`CE_IIW_wt`** (29.40 MPa), **`atomic_size_mismatch_pct`** (27.99 MPa), and **`Mn_wt_pct`** (24.36 MPa). Eight of the top 14 features are engineered physics/metallurgy descriptors.

### Diagnostic & Interpretability Figures

![CV Comparison](figures/cv_comparison.png)

![Parity Plot — LightGBM](figures/parity_best_model.png)

| Global SHAP Importance | Directional SHAP Beeswarm |
| :---: | :---: |
| ![SHAP Bar](figures/shap_importance_bar.png) | ![SHAP Beeswarm](figures/shap_beeswarm.png) |

---

## Roadmap
- [ ] Add `y`-scrambling permutation test to verify statistical significance above chance correlation.
- [ ] Add Gaussian Process Regression (GPR) with uncertainty quantification (predictive std / error bars).
- [ ] Add nested CV / Optuna hyperparameter tuning strictly inside outer training folds.
- [ ] Extend benchmark suite to additional open alloy datasets (e.g., NIMS fatigue steel, Mendeley steels).
- [ ] Add GitHub Actions CI workflow running `pytest` on every push.

---

## License
MIT License — feel free to adapt for research and portfolio use.
