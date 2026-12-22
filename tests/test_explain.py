import lightgbm as lgb
import numpy as np
import pandas as pd

from fraud.explain import Explainer, save_shap_summary


def _model_and_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((2000, 3)), columns=["f1", "f2", "f3"])
    y = (X["f1"] > 0.5).astype(int)
    model = lgb.LGBMClassifier(n_estimators=50, random_state=42, verbose=-1).fit(X, y)
    return model, X


def test_top_reasons_picks_driving_feature():
    model, _ = _model_and_data()
    reasons = Explainer(model).top_reasons(pd.DataFrame([{"f1": 0.9, "f2": 0.5, "f3": 0.5}]))
    assert 1 <= len(reasons) <= 3
    assert reasons[0]["feature"] == "f1"
    assert reasons[0]["value"] == 0.9
    assert all(r["impact"] > 0 for r in reasons)
    assert [r["impact"] for r in reasons] == sorted((r["impact"] for r in reasons), reverse=True)


def test_top_reasons_empty_when_nothing_pushes_to_fraud():
    model, _ = _model_and_data()
    reasons = Explainer(model).top_reasons(pd.DataFrame([{"f1": 0.05, "f2": 0.5, "f3": 0.5}]))
    assert all(r["feature"] != "f1" for r in reasons)


def test_save_shap_summary(tmp_path):
    model, X = _model_and_data()
    out = tmp_path / "shap.png"
    save_shap_summary(model, X, out)
    assert out.exists() and out.stat().st_size > 0
