# Credit Risk Modeling (Loan Default Prediction)

Predicts the probability of loan default using LightGBM, with features engineered in SQL across three related tables (307K loan applications, 1.7M bureau records, 1.7M previous applications). Includes probability calibration and business threshold analysis (can be adjusted according to risk appetite of the bank).

---

## Dataset

[Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk/data): 307,511 loan applications, 8.07% default rate.

This project uses three of the seven available tables: application_train, bureau & previous_application.

Download `application_train.csv`, `bureau.csv`, and `previous_application.csv` and place them in `data/`.

---

## Exploratory Data Analysis

- **8.07% default rate** : class imbalance, addressed with `scale_pos_weight ~11.4` in tree models
- **DAYS_EMPLOYED anomaly**: the value `365243` (a placeholder for retired/unemployed applicants) appears in a lot of rows. Flagged as a binary indicator and replaced with NaN instead of dropping, since the anomaly also carries signal.
- **EXT_SOURCE_1/2/3** (external credit scores) are the strongest individual predictors and have correlation with TARGET of -0.155, -0.161, and -0.179 respectively. EXT_SOURCE_1 has 56.4% missing data but was kept instead of dropping because of its predictive strength.
- Categorical features (education, income type, occupation) had default-rate variation across categories, confirming they carry signal.

---

## SQL Feature Engineering

Bureau and previous-application tables were aggregated from millions of rows to one row per customer using SQL `GROUP BY` queries, then merged onto the main table via `SK_ID_CURR`.


**Features engineered:**
- **Bureau**: loan count, active loan count, average credit, total debt, total overdue amount, max days overdue, count of overdue loans
- **Previous application**: application count, approved/refused counts, refusal rate
- **Application-level ratios**: `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM`, `CREDIT_GOODS_RATIO`, `EXT_SOURCE_MEAN`, `EXT_SOURCE_MIN`

---

## Modeling

Five models trained and compared on an identical test set.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Dummy Classifier | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression (no ratio features) | 0.164 | 0.680 | 0.265 | 0.755 |
| Logistic Regression (with ratio features) | 0.164 | 0.677 | 0.264 | 0.756 |
| Random Forest | 0.187 | 0.586 | 0.284 | 0.754 |
| XGBoost | 0.192 | 0.635 | 0.295 | 0.773 |
| **LightGBM** | 0.180 | 0.676 | 0.284 | **0.775** |
| LightGBM (Calibrated, threshold=0.175) | 0.264 | 0.424 | 0.326 | 0.775 |

LightGBM was selected as the final model.

---

## Probability Calibration

Banks use a predicted probability of default to price loans and set credit limits.

Platt scaling was applied on a separate calibration set. After calibration, the mean predicted probability dropped to 7.98%, almost equal to the true value of 8.07%.

![Calibration Curve](assets/calibration_curve.png)
---

## Business Threshold Analysis

**Chosen threshold: 0.175**

This can be changed based on the risk appetite of the bank. A higher threshold will flag most customer as default, increasing the number of good customers lost. A lower threshold will catch fewer defaults, but it will also reduce false rejections.

---

## SHAP Explainability

![SHAP Summary](assets/shap_summary.png)

The top predictors validate both the raw data and the engineered features:

- **EXT_SOURCE_MEAN** and **EXT_SOURCE_MIN** (engineered combinations of the three external credit scores) are the most influential features.
- **Bureau overdue features** (`bureau_total_overdue`, `bureau_max_days_overdue`) and **PREV_REFUSAL_RATE** appear prominently, so the added tables were important.
- **Application-level ratios** (`CREDIT_GOODS_RATIO`, `CREDIT_TERM`) outrank some raw EXT_SOURCE columns individually.

---

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, pandasql, matplotlib, seaborn

---