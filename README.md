# Bike-Share Demand Planner

A Streamlit application that forecasts hourly bike-share demand for the UCI Bike Sharing dataset.

## Features

- 24-hour demand forecasts
- Baseline, feature, and autoregression models
- Actual-versus-predicted charts
- MAE and RMSE comparisons
- Peak-hour recommendations
- Model explanations
- What-if validation
- Lower-confidence warnings for unusual days

## Models

- **Baseline:** Uses the count from the same hour seven days earlier
- **Feature model:** HistGradientBoostingRegressor
- **Autoregression:** AutoReg with 24-hour and 168-hour lags

The feature model uses 120 days of training history, lags of 24 and 168 hours, and depth 8.

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline | 63.06 | 110.35 |
| Feature model | 50.63 | 77.53 |
| Autoregression | 94.82 | 122.61 |

## Installation

Requires Python and Windows PowerShell.

```powershell
cd D:\RAP
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
