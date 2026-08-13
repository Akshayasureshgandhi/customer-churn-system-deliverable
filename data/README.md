# data/processed_churn.csv

Source: Kaggle *Customer Churn Prediction Dataset*
(https://www.kaggle.com/datasets/isandeep06/customer-churn-prediction-dataset-1m),
~1,000,000 rows / 28 raw features.

This file is the **already-processed** output of an upstream pipeline. It is
treated as the ML-ready input for this project and is not reprocessed here.
The upstream pipeline performed:

1. Duplicate row removal
2. Invalid-value handling
3. Missing-value handling
4. Categorical encoding (one-hot): `gender`, `education`, `marital_status`,
   `contract`, `payment_method`, `paperless_billing`
5. Feature engineering: `charge_per_service`, `avg_charge_per_tenure`,
   `complaint_rate`, `services_bundle_count`
6. Removal of irrelevant raw identifier columns
7. Numerical type conversion

Result: 1,000,000 rows × 43 columns, target column `churn` (binary,
9.92% positive rate). Verified via `src/validation/validate_data.py`:
0 missing values, 0 duplicates, 0 infinite values, 0 zero-variance
features.
