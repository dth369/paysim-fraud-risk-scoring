"""Replay the start of the TEST period against the running API, in time order.

The API warm-starts its destination history from train+valid (history.joblib),
so replaying a contiguous slice from the first test step keeps history features
identical to training. Out-of-scope types are skipped (the API approves them).

Usage:  python scripts/simulate.py --url http://localhost:8000 --n 3000
"""
import argparse
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud.config import DATA_PATH  # noqa: E402
from fraud.data import filter_fraud_types, load_raw, time_split  # noqa: E402

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=3000)
    args = parser.parse_args()

    _, _, test = time_split(filter_fraud_types(load_raw(DATA_PATH)))
    rows = test.sort_values("step", kind="stable").head(args.n)
    print(f"replaying {len(rows):,} transactions, steps {rows.step.min()}-{rows.step.max()}, "
          f"{int(rows.isFraud.sum())} fraud")

    decisions, latencies = [], []
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for tx in rows[COLUMNS].to_dict(orient="records"):
            tx = {k: (v.item() if hasattr(v, "item") else v) for k, v in tx.items()}
            t0 = time.perf_counter()
            r = client.post("/score", json=tx)
            latencies.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            decisions.append(r.json()["decision"])

    rows = rows.assign(decision=decisions)
    print("\nDecision x actual label")
    print(pd.crosstab(rows.decision, rows.isFraud.map({0: "normal", 1: "fraud"}), margins=True).to_string())
    fraud = rows[rows.isFraud == 1]
    stopped = fraud.decision.isin(["BLOCK", "REVIEW"])
    print(f"\nfraud amount stopped (BLOCK+REVIEW): {fraud.amount[stopped].sum():,.0f} "
          f"of {fraud.amount.sum():,.0f} ({fraud.amount[stopped].sum() / max(fraud.amount.sum(), 1):.1%})")
    print(f"normal transactions sent to review/block: {(rows[rows.isFraud == 0].decision != 'APPROVE').mean():.2%}")
    lat = np.array(latencies)
    print(f"latency (round trip) p50={np.percentile(lat, 50):.1f}ms p95={np.percentile(lat, 95):.1f}ms "
          f"p99={np.percentile(lat, 99):.1f}ms")


if __name__ == "__main__":
    main()
