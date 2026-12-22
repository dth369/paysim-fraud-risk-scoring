import numpy as np
import pandas as pd

from fraud.features import STATELESS_FEATURES, add_stateless_features


def row(**overrides) -> pd.DataFrame:
    """One PaySim transaction; override any column."""
    base = {
        "step": 27, "type": "TRANSFER", "amount": 300.0,
        "nameOrig": "C1", "oldbalanceOrg": 1000.0, "newbalanceOrig": 700.0,
        "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 300.0,
        "isFraud": 0, "isFlaggedFraud": 0,
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_feature_list_is_exact():
    assert STATELESS_FEATURES == [
        "amount", "log_amount", "is_transfer", "hour",
        "orig_balance_error", "dest_balance_error",
        "orig_emptied", "dest_zero_before_after", "amount_to_balance",
    ]


def test_all_features_present(paysim):
    out = add_stateless_features(paysim)
    assert set(STATELESS_FEATURES) <= set(out.columns)
    assert len(out) == len(paysim)


def test_balance_errors_zero_when_books_balance():
    out = add_stateless_features(row()).iloc[0]
    assert out["orig_balance_error"] == 0
    assert out["dest_balance_error"] == 0


def test_balance_errors_when_books_do_not_balance():
    # Books do not balance: sender shows 0 before and after, dest never changes.
    # (In PaySim this pattern is common in NORMAL transactions; fraud usually
    # drains the sender exactly, giving orig_balance_error == 0.)
    out = add_stateless_features(
        row(oldbalanceOrg=0.0, newbalanceOrig=0.0, amount=500.0,
            oldbalanceDest=0.0, newbalanceDest=0.0)
    ).iloc[0]
    assert out["orig_balance_error"] == -500
    assert out["dest_balance_error"] == 500


def test_amount_to_balance_zero_balance_is_finite():
    out = add_stateless_features(row(oldbalanceOrg=0.0, amount=500.0)).iloc[0]
    assert out["amount_to_balance"] == 500
    assert np.isfinite(out["amount_to_balance"])


def test_hour_and_type_flags():
    out = add_stateless_features(row(step=27, type="CASH_OUT")).iloc[0]
    assert out["hour"] == 3
    assert out["is_transfer"] == 0
    assert add_stateless_features(row(type="TRANSFER")).iloc[0]["is_transfer"] == 1


def test_binary_flags():
    out = add_stateless_features(
        row(newbalanceOrig=0.0, oldbalanceOrg=300.0,
            oldbalanceDest=0.0, newbalanceDest=0.0)
    ).iloc[0]
    assert out["orig_emptied"] == 1
    assert out["dest_zero_before_after"] == 1
    normal = add_stateless_features(row()).iloc[0]
    assert normal["orig_emptied"] == 0
    assert normal["dest_zero_before_after"] == 0


def test_log_amount():
    out = add_stateless_features(row(amount=np.e - 1)).iloc[0]
    assert np.isclose(out["log_amount"], 1.0)


def test_does_not_mutate_input(paysim):
    before = paysim.copy()
    add_stateless_features(paysim)
    pd.testing.assert_frame_equal(paysim, before)
