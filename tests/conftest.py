import numpy as np
import pandas as pd
import pytest

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def make_paysim(n: int = 200, n_steps: int = 10, fraud_rate: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """Synthetic frame with the PaySim schema."""
    rng = np.random.default_rng(seed)
    amount = rng.uniform(10, 5000, n).round(2)
    old_orig = rng.uniform(0, 10000, n).round(2)
    old_dest = rng.uniform(0, 10000, n).round(2)
    return pd.DataFrame({
        "step": np.sort(rng.integers(1, n_steps + 1, n)),
        "type": rng.choice(TYPES, n),
        "amount": amount,
        "nameOrig": [f"C{i}" for i in range(n)],
        "oldbalanceOrg": old_orig,
        "newbalanceOrig": np.maximum(old_orig - amount, 0),
        "nameDest": rng.choice([f"C9{i}" for i in range(20)], n),
        "oldbalanceDest": old_dest,
        "newbalanceDest": old_dest + amount,
        "isFraud": (rng.random(n) < fraud_rate).astype(int),
        "isFlaggedFraud": 0,
    })


@pytest.fixture
def paysim() -> pd.DataFrame:
    return make_paysim()
