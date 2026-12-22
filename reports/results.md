# Training results

Split by time: train 1,951,895 rows (steps 1-323), valid 410,437 (324-377), test 408,077 (378-743).
Fraud rate: train 0.187%, valid 0.136%, test 0.983% (test PR-AUC is not comparable to valid).

## Model comparison (valid set)

| name                       |   valid PR-AUC |   valid Recall@P90 |
|:---------------------------|---------------:|-------------------:|
| rule_isFlaggedFraud        |         0.0014 |             0.0000 |
| logreg_baseline            |         0.2361 |             0.0000 |
| isolation_forest           |         0.0115 |             0.0000 |
| lgbm_none                  |         0.9287 |             0.8393 |
| lgbm_scale_pos_weight      |         0.7921 |             0.0000 |
| lgbm_smote                 |         0.9980 |             1.0000 |
| lgbm_with_post_tx_features |         1.0000 |             1.0000 |
| lgbm_optuna                |         1.0000 |             1.0000 |

Best imbalance strategy: `lgbm_smote`; tuned with Optuna.

## Final model on test (used once)

PR-AUC 0.9999, Recall@P90 0.9998.

| Band | Threshold | Precision | Recall | Flagged | Fraud amount caught |
|---|---|---|---|---|---|
| Rule isFlaggedFraud | 1.0000 | 1.000 | 0.003 | 0.0032% | 1.1% |
| Model REVIEW (cost-optimal) | 0.0114 | 0.919 | 1.000 | 1.0694% | 100.0% |
| Model BLOCK (precision >= 0.95 on valid) | 0.9918 | 1.000 | 0.757 | 0.7437% | 92.1% |
