import numpy as np
import pandas as pd

from fraud.drift import drift_report, psi, psi_status

rng = np.random.default_rng(42)


def test_identical_distributions_near_zero():
    x = rng.normal(0, 1, 5000)
    assert psi(x, x) < 0.01


def test_shifted_distribution_is_drift():
    assert psi(rng.normal(0, 1, 5000), rng.normal(1, 1, 5000)) > 0.25


def test_constant_current_is_finite():
    value = psi(rng.normal(0, 1, 5000), np.zeros(1000))
    assert np.isfinite(value) and value > 0.25


def test_current_outside_reference_range_is_finite():
    value = psi(rng.uniform(0, 1, 5000), rng.uniform(10, 11, 1000))
    assert np.isfinite(value) and value > 0.25


def test_constant_reference_is_finite():
    assert np.isfinite(psi(np.ones(1000), rng.normal(0, 1, 1000)))


def test_status_thresholds():
    assert psi_status(0.05) == "ok"
    assert psi_status(0.1) == "warn"
    assert psi_status(0.25) == "warn"
    assert psi_status(0.26) == "drift"


def test_drift_report_sorted_with_status():
    ref = pd.DataFrame({"a": rng.normal(0, 1, 3000), "b": rng.normal(0, 1, 3000)})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 3000), "b": rng.normal(2, 1, 3000)})
    report = drift_report(ref, cur, ["a", "b"])
    assert list(report.columns) == ["feature", "psi", "status"]
    assert report.iloc[0]["feature"] == "b" and report.iloc[0]["status"] == "drift"
    assert report.iloc[1]["status"] == "ok"
