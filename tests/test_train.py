import json

import joblib

from conftest import make_paysim
from fraud.train import FEATURES, POST_TX_FEATURES, run


def test_run_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    csv = tmp_path / "tx.csv"
    make_paysim(n=3000, n_steps=60, fraud_rate=0.1).to_csv(csv, index=False)

    result = run(csv, nrows=None, n_trials=2, model_dir=tmp_path / "models", report_dir=tmp_path / "reports")

    for name in ("model.joblib", "iso.joblib", "metadata.json", "history.joblib", "reference.joblib"):
        assert (tmp_path / "models" / name).exists()
    meta = json.loads((tmp_path / "models" / "metadata.json").read_text())
    assert meta["features"] == FEATURES
    # the deployed model must not use post-transaction balances (leakage)
    assert not set(POST_TX_FEATURES) & set(meta["features"])
    assert 0 <= meta["review_threshold"] <= meta["block_threshold"] <= 1
    assert {"valid", "test"} <= set(meta["metrics"])
    assert (tmp_path / "reports" / "results.md").exists()
    assert (tmp_path / "reports" / "shap_summary.png").exists()
    run_names = {r["name"] for r in result["runs"]}
    assert {"rule_isFlaggedFraud", "logreg_baseline", "isolation_forest",
            "lgbm_none", "lgbm_scale_pos_weight", "lgbm_smote", "lgbm_optuna", "lgbm_with_post_tx_features"} <= run_names
    reference = joblib.load(tmp_path / "models" / "reference.joblib")
    assert reference["columns"] == FEATURES + ["probability"]
    assert 0 < reference["values"].shape[0] <= 20_000
    # The API image has no pyarrow: no artifact may need it to unpickle.
    for artifact in (tmp_path / "models").glob("*.joblib"):
        assert b"pyarrow" not in artifact.read_bytes(), artifact.name
    model = joblib.load(tmp_path / "models" / "model.joblib")
    assert hasattr(model, "predict_proba")


def test_lgbm_defaults_are_stable_for_rare_positives():
    # With 0.19% fraud, hessians are tiny; LightGBM's default min_child_weight
    # (1e-3) let leaves take huge values and boosting oscillated (train PR-AUC
    # 0.94 -> 0.58 -> 0.80), so early stopping always kept tree #1.
    from fraud.train import _lgbm
    params = _lgbm().get_params()
    assert params["min_child_weight"] >= 1
    assert params["metric"] == "average_precision"
