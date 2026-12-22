"""Training pipeline: compare models and imbalance strategies, tune, save.

Usage (from src/):  python -m fraud.train [--nrows N] [--trials 30]

Every model is scored on the VALID set (time-based). Thresholds are picked
on VALID too; TEST is used once, at the end, for the reported numbers.
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud.config import DATA_PATH, MODEL_DIR, RANDOM_STATE, REPORT_DIR, ROOT, TARGET
from fraud.data import filter_fraud_types, load_raw, time_split
from fraud.evaluate import (
    cost_optimal_threshold, pr_auc, precision_threshold, recall_at_precision,
)
from fraud.explain import save_shap_summary
from fraud.features import STATELESS_FEATURES, add_stateless_features
from fraud.history import HISTORY_FEATURES, DestHistory, add_history_features_batch

# Only information known BEFORE the transaction executes. Features built from
# newbalance* make PaySim perfectly separable (valid PR-AUC 1.0) because the
# simulator's books do not balance for normal transactions; a real system
# scoring a pending transaction has no post-transaction balance.
PRE_TX_FEATURES = ["amount", "log_amount", "is_transfer", "hour", "amount_to_balance",
                   "oldbalanceOrg", "oldbalanceDest"]
POST_TX_FEATURES = ["orig_balance_error", "dest_balance_error", "orig_emptied", "dest_zero_before_after"]
assert set(PRE_TX_FEATURES + POST_TX_FEATURES) == set(STATELESS_FEATURES) | {"oldbalanceOrg", "oldbalanceDest"}
BASE_FEATURES = PRE_TX_FEATURES + HISTORY_FEATURES
FEATURES = BASE_FEATURES + ["iso_score"]
EXPERIMENT = "paysim-fraud"


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to fraud-prone types, then add all features.

    History is computed on the whole filtered frame before splitting: each
    row only looks at strictly earlier steps, so this is real past data.
    """
    return add_history_features_batch(add_stateless_features(filter_fraud_types(df)))


def _scores(y, p) -> dict:
    return {"pr_auc": pr_auc(y, p), "recall_at_p90": recall_at_precision(y, p, 0.90)}


def _threshold_report(y, p, amount, threshold: float) -> dict:
    y, p, amount = np.asarray(y), np.asarray(p), np.asarray(amount)
    flagged = p >= threshold
    tp = int((flagged & (y == 1)).sum())
    return {
        "threshold": float(threshold),
        "precision": tp / max(int(flagged.sum()), 1),
        "recall": tp / max(int((y == 1).sum()), 1),
        "flagged_rate": float(flagged.mean()),
        "fraud_amount_caught_pct": float(amount[flagged & (y == 1)].sum() / max(amount[y == 1].sum(), 1e-9)),
    }


def _lgbm(params: dict | None = None, **extra) -> lgb.LGBMClassifier:
    # min_child_weight=1: default 1e-3 made boosting diverge on 0.19% positives.
    # metric: early-stop on PR-AUC only, not the default logloss.
    base = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_weight=1.0,
                metric="average_precision", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    base.update(params or {})
    base.update(extra)
    return lgb.LGBMClassifier(**base)


def _fit_lgbm(model, X_tr, y_tr, X_va, y_va):
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


def _log_run(name: str, params: dict, metrics: dict, runs: list) -> None:
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({f"valid_{k}": v for k, v in metrics.items()})
    runs.append({"name": name, **metrics})
    print(f"{name:24s} PR-AUC={metrics['pr_auc']:.4f}  Recall@P90={metrics['recall_at_p90']:.4f}")


def run(data_path: Path, nrows: int | None, n_trials: int, model_dir: Path, report_dir: Path) -> dict:
    mlflow.set_tracking_uri(os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment(EXPERIMENT)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = build_dataset(load_raw(data_path, nrows=nrows))
    train, valid, test = time_split(df)
    y_tr, y_va, y_te = train[TARGET], valid[TARGET], test[TARGET]
    print(f"train={len(train):,} valid={len(valid):,} test={len(test):,} "
          f"fraud={int(y_tr.sum())}/{int(y_va.sum())}/{int(y_te.sum())}")
    runs: list[dict] = []

    # 1. Existing rule
    _log_run("rule_isFlaggedFraud", {"model": "rule"}, _scores(y_va, valid["isFlaggedFraud"]), runs)

    # 2. Linear baseline
    X_tr, X_va = train[BASE_FEATURES].astype(float), valid[BASE_FEATURES].astype(float)
    logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    logreg.fit(X_tr, y_tr)
    _log_run("logreg_baseline", {"model": "logreg", "class_weight": "balanced"},
             _scores(y_va, logreg.predict_proba(X_va)[:, 1]), runs)

    # 3. Unsupervised anomaly score; also becomes a feature for the trees
    iso = IsolationForest(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1).fit(X_tr)
    for part in (train, valid, test):
        part["iso_score"] = -iso.score_samples(part[BASE_FEATURES].astype(float))
    _log_run("isolation_forest", {"model": "isolation_forest", "n_estimators": 200},
             _scores(y_va, valid["iso_score"]), runs)

    X_tr, X_va, X_te = (p[FEATURES].astype(float) for p in (train, valid, test))

    # 4-6. Imbalance strategies on LightGBM
    candidates = {}
    neg_pos = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    # SMOTE target minority/majority ratio: 0.1 on PaySim (~0.002 today); must exceed the current one.
    smote_ratio = min(1.0, max(0.1, 2 / neg_pos))
    variants = {
        "lgbm_none": ({}, X_tr, y_tr),
        "lgbm_scale_pos_weight": ({"scale_pos_weight": neg_pos}, X_tr, y_tr),
        "lgbm_smote": ({}, *SMOTE(sampling_strategy=smote_ratio, random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)),
    }
    for name, (extra, X_fit, y_fit) in variants.items():
        model = _fit_lgbm(_lgbm(**extra), X_fit, y_fit, X_va, y_va)
        metrics = _scores(y_va, model.predict_proba(X_va)[:, 1])
        _log_run(name, {"model": "lightgbm", **extra, "best_iteration": model.best_iteration_}, metrics, runs)
        candidates[name] = (metrics["pr_auc"], extra, X_fit, y_fit)
    best_variant = max(candidates, key=lambda k: candidates[k][0])

    # Leakage demo: same model plus post-transaction features (not deployed)
    leaky_cols = FEATURES + POST_TX_FEATURES
    leaky = _fit_lgbm(_lgbm(), train[leaky_cols].astype(float), y_tr, valid[leaky_cols].astype(float), y_va)
    _log_run("lgbm_with_post_tx_features", {"model": "lightgbm", "note": "leakage demo, not deployed"},
             _scores(y_va, leaky.predict_proba(valid[leaky_cols].astype(float))[:, 1]), runs)
    _, best_extra, X_fit, y_fit = candidates[best_variant]

    # 7. Optuna on the best strategy
    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 255),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 500),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
        }
        model = _fit_lgbm(_lgbm(params, **best_extra), X_fit, y_fit, X_va, y_va)
        trial.set_user_attr("best_iteration", int(model.best_iteration_ or params["n_estimators"]))
        return pr_auc(y_va, model.predict_proba(X_va)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)
    best_params = {**study.best_params, "n_estimators": study.best_trial.user_attrs["best_iteration"]}
    final = _lgbm(best_params, **best_extra).fit(X_fit, y_fit)
    p_va = final.predict_proba(X_va)[:, 1]
    _log_run("lgbm_optuna", {"model": "lightgbm", "strategy": best_variant, **best_params},
             _scores(y_va, p_va), runs)

    # Thresholds on VALID, then one look at TEST
    review_t = cost_optimal_threshold(y_va, p_va, valid["amount"])
    block_t = max(precision_threshold(y_va, p_va, 0.95), review_t)
    review_t = min(review_t, block_t)
    p_te = final.predict_proba(X_te)[:, 1]
    metrics = {
        "valid": {**_scores(y_va, p_va), "review": _threshold_report(y_va, p_va, valid["amount"], review_t),
                  "block": _threshold_report(y_va, p_va, valid["amount"], block_t)},
        "test": {**_scores(y_te, p_te), "review": _threshold_report(y_te, p_te, test["amount"], review_t),
                 "block": _threshold_report(y_te, p_te, test["amount"], block_t),
                 "rule_isFlaggedFraud": _threshold_report(y_te, test["isFlaggedFraud"], test["amount"], 1)},
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, model_dir / "model.joblib")
    joblib.dump(iso, model_dir / "iso.joblib")
    # Warm-start state for the API: everything before the test period.
    past = pd.concat([train, valid])[["nameDest", "step", "amount"]]
    joblib.dump(DestHistory.from_frame(past), model_dir / "history.joblib")
    # Reference sample for drift monitoring (PSI): what "normal" input looks like.
    # Stored as plain numpy + column names: a pickled DataFrame can carry
    # pyarrow-backed dtypes that the slim API image cannot load.
    reference = X_va.assign(probability=p_va).sample(min(20_000, len(X_va)), random_state=RANDOM_STATE)
    joblib.dump({"columns": [str(c) for c in reference.columns], "values": reference.to_numpy(dtype=float)},
                model_dir / "reference.joblib")
    metadata = {
        "features": FEATURES, "base_features": BASE_FEATURES,
        "review_threshold": float(review_t), "block_threshold": float(block_t),
        "strategy": best_variant, "params": best_params, "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with mlflow.start_run(run_name="final_model"):
        mlflow.log_params({"strategy": best_variant, **best_params})
        mlflow.log_metrics({"review_threshold": review_t, "block_threshold": block_t,
                            "test_pr_auc": metrics["test"]["pr_auc"],
                            "test_recall_at_p90": metrics["test"]["recall_at_p90"]})
        mlflow.log_artifacts(str(model_dir), artifact_path="model")

    # SHAP on valid: every fraud row plus a sample of normal rows
    shap_rows = pd.concat([X_va[y_va == 1], X_va[y_va == 0].sample(min(4000, int((y_va == 0).sum())),
                                                                 random_state=RANDOM_STATE)])
    save_shap_summary(final, shap_rows, report_dir / "shap_summary.png")

    result = {"runs": runs, "best_variant": best_variant, "metadata": metadata}
    _write_report(result, train, valid, test, report_dir)
    return result


def _write_report(result: dict, train, valid, test, report_dir: Path) -> None:
    m = result["metadata"]
    t = m["metrics"]["test"]
    rows = pd.DataFrame(result["runs"]).rename(columns={"pr_auc": "valid PR-AUC", "recall_at_p90": "valid Recall@P90"})

    def band(name: str, r: dict) -> str:
        return (f"| {name} | {r['threshold']:.4f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                f"{r['flagged_rate']:.4%} | {r['fraud_amount_caught_pct']:.1%} |")

    lines = [
        "# Training results", "",
        f"Split by time: train {len(train):,} rows (steps {train.step.min()}-{train.step.max()}), "
        f"valid {len(valid):,} ({valid.step.min()}-{valid.step.max()}), "
        f"test {len(test):,} ({test.step.min()}-{test.step.max()}).",
        f"Fraud rate: train {train[TARGET].mean():.3%}, valid {valid[TARGET].mean():.3%}, "
        f"test {test[TARGET].mean():.3%} (test PR-AUC is not comparable to valid).", "",
        "## Model comparison (valid set)", "", rows.to_markdown(index=False, floatfmt=".4f"), "",
        f"Best imbalance strategy: `{result['best_variant']}`; tuned with Optuna.", "",
        "## Final model on test (used once)", "",
        f"PR-AUC {t['pr_auc']:.4f}, Recall@P90 {t['recall_at_p90']:.4f}.", "",
        "| Band | Threshold | Precision | Recall | Flagged | Fraud amount caught |",
        "|---|---|---|---|---|---|",
        band("Rule isFlaggedFraud", t["rule_isFlaggedFraud"]),
        band("Model REVIEW (cost-optimal)", t["review"]),
        band("Model BLOCK (precision >= 0.95 on valid)", t["block"]), "",
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    run(DATA_PATH, args.nrows, args.trials, MODEL_DIR, REPORT_DIR)


if __name__ == "__main__":
    main()
