"""Stateless features: computed from a single transaction, no history needed.

Each feature comes from an EDA finding (reports/eda.md):
- is_transfer: TRANSFER fraud rate is 4x CASH_OUT (0.77% vs 0.18%)
- hour: fraud rate 16-22% at 3-6am vs ~0.07% during the day
- orig_balance_error: sender books balance in 99.5% of fraud vs 9.5% of normal
- dest_balance_error / dest_zero_before_after: half of fraud leaves dest at 0
- orig_emptied: 98% of fraud drains the sender to 0
- amount_to_balance: fraud moves ~100% of the balance (median 1.00)
"""
import numpy as np
import pandas as pd

STATELESS_FEATURES = [
    "amount", "log_amount", "is_transfer", "hour",
    "orig_balance_error", "dest_balance_error",
    "orig_emptied", "dest_zero_before_after", "amount_to_balance",
]


def add_stateless_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with STATELESS_FEATURES added as columns."""
    df = df.copy()

    # Amounts span 0 to ~92M: log compresses the range for linear models.
    df["log_amount"] = np.log1p(df["amount"])
    df["is_transfer"] = (df["type"] == "TRANSFER").astype(int)
    # 1 step = 1 hour of simulation.
    df["hour"] = df["step"] % 24

    # 0 when the books balance; non-zero means the recorded balances
    # do not explain the amount that moved.
    df["orig_balance_error"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["dest_balance_error"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

    df["orig_emptied"] = (df["newbalanceOrig"] == 0).astype(int)
    df["dest_zero_before_after"] = (
        (df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0)
    ).astype(int)

    # +1 avoids dividing by zero when the sender's balance is 0.
    df["amount_to_balance"] = df["amount"] / (df["oldbalanceOrg"] + 1)

    return df
