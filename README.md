# Tea Harvest Prediction - Uruwala Estate

This repository contains an end-to-end machine learning workflow to predict monthly tea harvest (kg) per field section for Uruwala Estate. The project combines weather patterns, agronomy activity logs, and time-series feature engineering to estimate near-term yield and compare multiple model families.

## Project Purpose

Tea yield planning depends on climate, section-level characteristics, and management actions such as weeding, fertilizing, dolamite application, and pruning. This project was built to:

- Estimate monthly harvest by section using historical records.
- Quantify model accuracy with time-aware validation.
- Understand which variables drive harvest variation.
- Produce a practical analysis notebook that can be rerun as new data arrives.

## What Is In This Project

- Data ingestion and cleaning from a single estate CSV.
- Feature engineering for seasonality, lagged harvest behavior, rolling windows, rain memory, and management history.
- Baseline and ML model training (Ridge, Random Forest, XGBoost).
- Hyperparameter tuning with Optuna.
- Evaluation with MAE, RMSE, and R2.
- Plot-level and estate-level prediction diagnostics.

## Data Summary

- Source file: `data/Uruwala_monthly_with_weather - Uruwala_monthly_with_weather.csv.csv`
- Granularity: monthly records per section
- Sections: 6 (`t1` to `t6`)
- Core columns:
  - Identity: `Year_Month`, `Section`, `Area`
  - Target: `Harvest` (kg)
  - Management flags: `Weeding`, `fertilizing`, `Dolamite`, `pruning`
  - Weather: temperature, pressure, humidity, dew point, wind, cloud, rainfall

The table includes months where harvest is missing and later months where harvest is available; the notebook handles this during training/validation preparation.

## Modeling Approach

### Feature Groups

- Section and area: encoded section plus physical area.
- Seasonality: calendar month.
- Agronomy actions: boolean management indicators.
- Weather: selected meteorological predictors.
- Time-series context:
  - `harvest_lag1`, `harvest_lag2`, `harvest_lag3`
  - `harvest_roll3_mean`, `harvest_roll3_std`
  - `rain_lag1`, `rain_roll3_mean`
  - `months_since_pruning`, `months_since_fertilizing`
  - `fert_last3`, `weed_last3`

### Models

- Baseline (section-wise average)
- Ridge Regression
- Random Forest Regressor
- XGBoost Regressor (GPU-capable when CUDA is available)

### Validation and Tuning

- Temporal split and month-aware testing.
- Leave-One-Month-Out style validation logic in the notebook.
- Optuna optimization for tuned versions of selected models.

## Repository Structure

```text
Uruwala_project/
|-- README.md
|-- requirements.txt
|-- setup.bat
|-- tea_harvest_prediction.ipynb
|-- data/
|   `-- Uruwala_monthly_with_weather - Uruwala_monthly_with_weather.csv.csv
|-- models/         # default model artifacts
`-- saved_models/   # tuned/optimized model artifacts
```

## Getting Started

### Prerequisites

- Python 3.9+
- Optional: NVIDIA GPU for faster XGBoost training

### Option 1: Windows quick setup

```bat
setup.bat
```

This installs dependencies from `requirements.txt` and checks GPU availability.

### Option 2: Manual setup

```bash
pip install -r requirements.txt
```

### Run the analysis

Open `tea_harvest_prediction.ipynb` in VS Code or Jupyter and run all cells from top to bottom.

## Output You Can Expect

- Model comparison tables (Baseline vs Ridge vs RF vs XGBoost)
- Error metrics (MAE, RMSE, R2)
- Section-level actual vs predicted comparisons
- Aggregated estate-level prediction checks
- Feature-importance views for tree-based models
- Residual and percentage-error diagnostics

## Key Project Notes

- The dataset is relatively small for supervised learning, so time-aware validation is important.
- Feature engineering from lagged harvest history is a major signal source.
- Management-event timing (especially pruning/fertilizing recency) helps explain short-term changes.

## License

This project is shared for educational and research use.
