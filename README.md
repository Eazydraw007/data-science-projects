[Uploading README (2).md…]()
# Early Detection of Financial Stress from Mobile Money Transactions

**Group members:** Omotunde Iyanu Femi, Morakinyo James  
**Submitted by:** Omotunde Iyanu Femi

Mobile money is central to everyday financial life across Africa. When financial pressure builds, customers often show warning signs in their transactions before any formal default. This project predicts which customers will experience liquidity stress in the next 30 days from six months of mobile money history. The full write-up is in [`Financial_Stress_Report.pdf`](Financial_Stress_Report.pdf).

| | |
|---|---|
| Target | `liquidity_stress_next_30d` (1 = stressed) |
| Training / test rows | 40,000 / 30,000 |
| Positive rate | 15% |
| Evaluation | 60% log loss + 40% ROC-AUC |
| Model | LightGBM, 10-model ensemble |
| Validation ROC-AUC | **0.903** |
| Validation log loss | **0.255** (always predicting 15% gives 0.42) |

## Files

| File | What it is |
|---|---|
| `financial_stress_model.py` | Feature engineering, training, cross-validation and prediction |
| `financial_stress_submission.csv` | Predicted probability of `liquidity_stress_next_30d` for each of the 30,000 test customers |
| `Financial_Stress_Report.pdf` / `.docx` | Full project report |

## Data

Each row is one customer snapshot with 182 input columns:
- **Customer profile:** ARPU, age, gender, region, smartphone use, segment and earning pattern.
- **Activity:** proportion of active days in the last 90 days.
- **Monthly behaviour (M1 = most recent, M6 = oldest):** volume, total value, highest amount and number of counterparties for paybill payments, merchant payments, bank transfers in, money received, deposits and withdrawals, plus the daily average balance for each month.

## Approach

**Feature engineering.** Stress shows up as change, so the monthly columns for each transaction type were turned into trend features. That adds about 220 features, for 406 in total:
- six-month mean, standard deviation and number of active months
- the last 3 months against the earlier 3, and month 1 against the average of months 2–6
- a linear slope across the six months
- monthly inflow (bank transfers in, money received, deposits), outflow (paybills, merchant payments, withdrawals) and net cash flow
- a buffer: latest balance divided by latest outflow

**Model.** LightGBM gradient-boosted trees (learning rate 0.02, 31 leaves, at least 50 samples per leaf, 30% feature sampling, L2 regularisation). Validated with stratified 5-fold cross-validation repeated over 2 seeds, with early stopping. The test prediction is the average of the 10 fitted models.

## Results

Out-of-fold ROC-AUC is 0.903 and log loss is 0.255. Fold AUC ranged from 0.896 to 0.906.

The most important features were:

| Rank | Feature | Meaning |
|---|---|---|
| 1 | `daily_avg_bal_r13_46` | Change in average balance: last 3 months vs earlier 3 |
| 2 | `daily_avg_bal_slope` | Six-month trend in balance |
| 3 | `net_recent` | Average net cash flow in the last two months |
| 4 | `m3_net` | Net cash flow three months ago |
| 5 | `deposit_total_value_r13_46` | Change in deposit value, recent vs earlier |

The strongest warning signs are a falling balance and shrinking net cash flow: money coming in through deposits and transfers drops while spending and withdrawals hold up. These trends matter far more than any single month's raw values.

## How to reproduce

1. Install the requirements: `pip install pandas numpy scikit-learn lightgbm`
2. Download the competition data. It isn't included here because it belongs to the challenge organisers.
3. Run the script with the folder that holds `Train (1).csv` and `Test.csv`:
   ```
   python financial_stress_model.py "path/to/financial stress"
   ```
   It prints the cross-validation scores and writes `financial_stress_submission.csv` to the current folder.

## Tools

Python, pandas, NumPy, scikit-learn, LightGBM.
