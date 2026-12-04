"""Loading PaySim and splitting it by time."""
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import FRAUD_TYPES

DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def load_raw(path: Path, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES, nrows=nrows)


def filter_fraud_types(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud only occurs in TRANSFER and CASH_OUT (see EDA)."""
    return df[df["type"].isin(FRAUD_TYPES)].reset_index(drop=True)


def time_split(
    df: pd.DataFrame, valid_frac: float = 0.15, test_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by `step` so that every step lands in exactly one set.

    Cut points are the steps where the cumulative share of rows first
    reaches 1 - valid - test and 1 - test.
    """
    counts = df["step"].value_counts().sort_index()
    cum = counts.cumsum().to_numpy() / len(df)
    steps = counts.index.to_numpy()
    train_end = steps[np.searchsorted(cum, 1 - valid_frac - test_frac)]
    valid_end = steps[np.searchsorted(cum, 1 - test_frac)]
    train = df[df["step"] <= train_end]
    valid = df[(df["step"] > train_end) & (df["step"] <= valid_end)]
    test = df[df["step"] > valid_end]
    return train, valid, test
