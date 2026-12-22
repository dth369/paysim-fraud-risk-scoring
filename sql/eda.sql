-- Exploratory analysis of PaySim. Source table: tx (one row per transaction).

-- name: fraud_by_type
-- Which transaction types carry fraud?
SELECT type,
       COUNT(*)                     AS n_tx,
       SUM(isFraud)                 AS n_fraud,
       ROUND(100 * AVG(isFraud), 4) AS fraud_rate_pct
FROM tx
GROUP BY type
ORDER BY n_fraud DESC, n_tx DESC;

-- name: fraud_by_hour
-- Does fraud concentrate at certain hours? (1 step = 1 hour)
SELECT step % 24                    AS hour,
       COUNT(*)                     AS n_tx,
       SUM(isFraud)                 AS n_fraud,
       ROUND(100 * AVG(isFraud), 4) AS fraud_rate_pct
FROM tx
GROUP BY hour
ORDER BY hour;

-- name: amount_quantiles_fraud_vs_normal
-- How do amounts differ between fraud and normal (fraud-prone types only)?
SELECT CASE WHEN isFraud = 1 THEN 'fraud' ELSE 'normal' END AS label,
       COUNT(*)                                AS n_tx,
       ROUND(QUANTILE_CONT(amount, 0.25), 2)   AS p25,
       ROUND(MEDIAN(amount), 2)                AS median,
       ROUND(QUANTILE_CONT(amount, 0.75), 2)   AS p75,
       ROUND(QUANTILE_CONT(amount, 0.99), 2)   AS p99,
       ROUND(MAX(amount), 2)                   AS max
FROM tx
WHERE type IN ('TRANSFER', 'CASH_OUT')
GROUP BY label;

-- name: rule_baseline
-- How well does the existing rule (isFlaggedFraud) catch fraud?
SELECT SUM(isFraud)                                     AS total_fraud,
       SUM(isFlaggedFraud)                              AS flagged,
       SUM(CASE WHEN isFlaggedFraud = 1 AND isFraud = 1 THEN 1 ELSE 0 END) AS flagged_and_fraud,
       ROUND(100.0 * SUM(CASE WHEN isFlaggedFraud = 1 AND isFraud = 1 THEN 1 ELSE 0 END)
             / NULLIF(SUM(isFraud), 0), 3)             AS rule_recall_pct
FROM tx;

-- name: orig_balance_emptied
-- Is "sender account drained to zero" a fraud signal?
SELECT newbalanceOrig = 0                AS orig_emptied,
       COUNT(*)                          AS n_tx,
       SUM(isFraud)                      AS n_fraud,
       ROUND(100 * AVG(isFraud), 4)      AS fraud_rate_pct,
       ROUND(100.0 * SUM(isFraud) / SUM(SUM(isFraud)) OVER (), 2) AS share_of_all_fraud_pct
FROM tx
WHERE type IN ('TRANSFER', 'CASH_OUT')
GROUP BY orig_emptied
ORDER BY orig_emptied;

-- name: dest_reuse
-- Are destination accounts reused? Compare fraud vs normal transactions
-- by how many times their nameDest appears in the whole dataset.
WITH dest_counts AS (
    SELECT nameDest, COUNT(*) AS dest_n
    FROM tx
    GROUP BY nameDest
)
SELECT CASE WHEN t.isFraud = 1 THEN 'fraud' ELSE 'normal' END AS label,
       COUNT(*)                                   AS n_tx,
       ROUND(AVG(d.dest_n), 2)                    AS avg_dest_appearances,
       ROUND(MEDIAN(d.dest_n), 2)                 AS median_dest_appearances,
       ROUND(100 * AVG(CASE WHEN d.dest_n = 1 THEN 1 ELSE 0 END), 2) AS pct_dest_seen_once
FROM tx t
JOIN dest_counts d USING (nameDest)
WHERE t.type IN ('TRANSFER', 'CASH_OUT')
GROUP BY label;

-- name: feature_signal
-- Evidence for each stateless feature: how often each pattern appears
-- in normal vs fraud transactions (fraud-prone types only).
SELECT CASE WHEN isFraud = 1 THEN 'fraud' ELSE 'normal' END AS label,
       COUNT(*) AS n_tx,
       ROUND(100 * AVG(CASE WHEN ABS(oldbalanceOrg - amount - newbalanceOrig) > 0.01 THEN 1 ELSE 0 END), 1) AS pct_orig_books_off,
       ROUND(100 * AVG(CASE WHEN ABS(oldbalanceDest + amount - newbalanceDest) > 0.01 THEN 1 ELSE 0 END), 1) AS pct_dest_books_off,
       ROUND(100 * AVG(CASE WHEN oldbalanceDest = 0 AND newbalanceDest = 0 THEN 1 ELSE 0 END), 1) AS pct_dest_zero_before_after,
       ROUND(100 * AVG(CASE WHEN type = 'TRANSFER' THEN 1 ELSE 0 END), 1) AS pct_transfer,
       ROUND(MEDIAN(amount / (oldbalanceOrg + 1)), 2) AS median_amount_to_balance
FROM tx
WHERE type IN ('TRANSFER', 'CASH_OUT')
GROUP BY label
ORDER BY label;
