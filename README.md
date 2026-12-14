# Data Science Projects: Financial Stress and Climate-Sensitive Mortality

**Group members:** Omotunde Iyanu Femi (Group leader), Morakinyo James

This repository has two binary classification projects. Each project has a model script and a prediction file for its test set. The full write-up is in [`Data_Science_Project_Report.pdf`](Data_Science_Project_Report.pdf).

| | Project 1: Financial stress | Project 2: Climate and health |
|---|---|---|
| Question | Will a mobile money customer face liquidity stress in the next 30 days? | Is a recorded death in Uganda climate-sensitive? |
| Training / test rows | 40,000 / 30,000 | 3,146 / 1,030 |
| Positive rate | 15% | 65% |
| Model | LightGBM, 10-model ensemble | LightGBM + CatBoost average |
| Validation ROC-AUC | 0.903 | 0.81 |
| Validation log loss | 0.255 (baseline 0.42) | 0.50 (baseline 0.65) |

## Files

| File | What it is |
|---|---|
| `financial_stress_model.py` | Project 1: feature engineering, training, cross-validation, prediction |
| `financial_stress_submission.csv` | Project 1: predicted probability of `liquidity_stress_next_30d` per test ID |
| `climate_health_model.py` | Project 2: feature engineering, training, cross-validation, prediction |
| `climate_health_submission.csv` | Project 2: predicted probability of `is_climate_sensitive` per test ID |
| `Data_Science_Project_Report.pdf` / `.docx` | Full project report |

## Project 1: Financial stress from mobile money transactions

**Goal:** predict which customers will experience financial stress in the next 30 days from six months of mobile money history. The score is 60% log loss and 40% ROC-AUC, so calibrated probabilities matter.

**Approach**
- Turned the monthly columns (paybill, merchant payments, bank transfers in, money received, deposits, withdrawals, daily average balance) into trend features: six-month mean and spread, the last 3 months against the earlier 3, a fitted slope, and the number of active months.
- Built monthly inflow, outflow and net cash flow, plus a balance-to-spending buffer. That gives 406 features in total.
- Trained LightGBM with stratified 5-fold cross-validation repeated over 2 seeds, with early stopping. The test prediction is the average of the 10 models.

**Results:** out-of-fold ROC-AUC 0.903, log loss 0.255. The strongest signals are a falling daily balance, shrinking recent net cash flow and dropping deposits.

## Project 2: Climate risk and health prediction

**Goal:** predict whether a death is climate-sensitive from age, sex, area type, location, date and the day's weather.

**Approach**
- Added date and season features (month, day of year as sine and cosine), the daily temperature range, a rain-day flag, age-group flags and the district taken from the location name.
- Averaged a LightGBM model and a CatBoost model.
- Validated with random stratified 5-fold cross-validation, and also with whole locations held out, because 10 test locations don't appear in training.

**Results:** ROC-AUC 0.81 and log loss 0.50 under both kinds of validation, so the model holds up on unseen locations. Age dominates. About 82–91% of deaths in children under 5 are climate-sensitive, against 29% for people over 65.

## How to reproduce

1. Install the requirements: `pip install pandas numpy scikit-learn lightgbm catboost`
2. Download the competition data (not included here because it belongs to the challenge organisers).
3. Run each script with the folder that holds that project's `Train (1).csv` and `Test.csv`:
   ```
   python financial_stress_model.py "path/to/financial stress"
   python climate_health_model.py "path/to/Climate Risk and Health Prediction"
   ```
   Each script prints its cross-validation scores and writes its submission CSV to the current folder.

## Tools

Python, pandas, NumPy, scikit-learn, LightGBM, CatBoost.
