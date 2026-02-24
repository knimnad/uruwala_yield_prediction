# 🍵 Tea Harvest Prediction — Uruwala Estate

Predict monthly tea harvest yield for **Uruwala Estate** using weather data, agricultural management practices and temporal features. Built with scikit-learn, XGBoost (GPU-accelerated) and Optuna hyperparameter tuning.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Models](#models)
- [Methodology](#methodology)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Results](#results)
- [Key Findings](#key-findings)
- [License](#license)

---

## Overview

This project forecasts the **total monthly tea harvest (kg)** for each plot (section) in Uruwala Estate. The goal is to support estate management with data-driven production planning by combining weather records, agricultural interventions and historical yield patterns.

| Item | Detail |
|------|--------|
| **Estate** | Uruwala |
| **Plots** | 6 sections |
| **Granularity** | Monthly, per plot |
| **Training period** | August 2025 – December 2025 (30 samples) |
| **Test period** | January 2026 (6 samples) |
| **Best metric** | Evaluated on MAE, RMSE and R² |

---

## Dataset

The dataset is a single CSV located at:

```
data/Uruwala_monthly_with_weather - Uruwala_monthly_with_weather.csv.csv
```

Each row represents **one plot for one month** and contains:

| Column Group | Examples |
|---|---|
| **Identity** | `Year_Month`, `Section`, `Area` |
| **Harvest** | `Harvest` (kg) — target variable |
| **Weather** | `avg_temp_C`, `total_rain_mm`, `avg_humidity_pct` |
| **Management** | `Weeding`, `fertilizing`, `Dolamite`, `pruning` (boolean flags) |

Data spans from **April 2024 to January 2026**, but harvest values are only available from **May 2025** onward.

---

## Features

The model uses **21 engineered features** grouped into five categories:

| Category | Features |
|---|---|
| **Plot identity** | `section_code`, `Area` |
| **Seasonality** | `month` |
| **Management practices** | `Weeding`, `fertilizing`, `Dolamite`, `pruning` |
| **Weather** | `avg_temp_C`, `total_rain_mm`, `avg_humidity_pct` |
| **Temporal lags & rolling** | `harvest_lag1/2/3`, `harvest_roll3_mean`, `harvest_roll3_std`, `rain_lag1`, `rain_roll3_mean` |
| **Derived management history** | `months_since_pruning`, `months_since_fertilizing`, `fert_last3`, `weed_last3` |

---

## Models

| Model | Description |
|---|---|
| **Baseline** | Per-section mean harvest from the training period |
| **Ridge Regression** | L2-regularized linear regression |
| **Random Forest** | Ensemble of decision trees (200 estimators) |
| **XGBoost** | Gradient-boosted trees with optional **CUDA GPU acceleration** |

All models are also tuned with **Optuna** (100–150 trials) using Leave-One-Month-Out cross-validation.

---

## Methodology

```
1. Load & Explore Data
   └── Distribution analysis, missing value audit

2. Preprocessing
   └── Boolean encoding, date parsing, label encoding, column cleanup

3. Correlation Analysis
   └── Harvest vs weather & management heatmaps

4. Feature Engineering
   └── Lag features, rolling stats, months-since events, cumulative management

5. Train / Test Split
   └── Train: 2025-08 → 2025-12 | Test: 2026-01

6. Model Training & Evaluation
   └── Baseline, Ridge, Random Forest, XGBoost

7. Feature Importance
   └── RF & XGBoost importance rankings

8. Leave-One-Month-Out Cross-Validation
   └── Robust evaluation on 5-fold temporal CV

9. Hyperparameter Tuning (Optuna)
   └── LOMO-CV objective, 100–150 trials per model

10. Final Summary & Diagnostics
    └── Residual analysis, percentage errors, estate-level aggregation
```

---

## Project Structure

```
Uruwala_project/
├── README.md
├── requirements.txt
├── setup.bat
├── tea_harvest_prediction.ipynb      # Main analysis notebook
└── data/
    └── Uruwala_monthly_with_weather - Uruwala_monthly_with_weather.csv.csv
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- (Optional) NVIDIA GPU with CUDA for XGBoost GPU acceleration

### Quick Setup (Windows)

```bash
# Clone the repository
git clone https://github.com/<your-username>/Uruwala_project.git
cd Uruwala_project

# Run the setup script
setup.bat
```

### Manual Setup

```bash
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Ridge Regression, Random Forest, metrics |
| `xgboost` | Gradient-boosted trees (CPU/GPU) |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualizations |
| `optuna` | Bayesian hyperparameter optimization |

### Run

Open `tea_harvest_prediction.ipynb` in **Jupyter Notebook** or **VS Code** and run all cells sequentially.

---

## Results

The notebook produces:

- **Per-plot predictions** — actual vs predicted harvest for each of the 6 sections
- **Whole-estate predictions** — aggregated actual vs predicted total for January 2026
- **Model comparison** — MAE, RMSE and R² across Baseline, Ridge, Random Forest and XGBoost (default and Optuna-tuned)
- **Feature importance** — ranked feature contributions for RF and XGBoost
- **Residual diagnostics** — scatter plots, absolute errors and percentage errors per plot

---

## Key Findings

- **Lag features** (previous months' harvest) are the strongest predictors of current yield
- **Pruning** has a strong negative short-term impact on harvest
- **Section identity** captures inherent plot-level yield differences
- **Optuna tuning** helps regularize models to prevent overfitting on the small training set (30 samples)
- **LOMO-CV objective** ensures tuned models generalize across months rather than memorizing individual folds

---

## License

This project is for educational and research purposes. Feel free to use and adapt.
