"""Destination-account history features.

nameOrig is 99.9% unique in PaySim, so history is tracked per nameDest.
EDA: 32.6% of fraud goes to a never-seen destination vs 2.3% of normal.

Window = the `window` steps strictly before the current step. Rows in the
same step never see each other, so the batch (training) and online (API)
versions agree and nothing leaks from the future.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

HISTORY_FEATURES = ["dest_txn_count_24h", "dest_amount_sum_24h", "dest_seen_before"]


def add_history_features_batch(df: pd.DataFrame, window: int = 24) -> pd.DataFrame:
    """Return a copy of `df` with HISTORY_FEATURES, vectorised over all rows.

    Aggregate per (nameDest, step), take running totals per destination,
    then for each row look up the totals as of step-1 and step-window-1
    with merge_asof; the window value is their difference.
    """
    out = df.copy()
    agg = (
        df.groupby(["nameDest", "step"], observed=True)["amount"]
        .agg(n="size", s="sum")
        .reset_index()
    )
    agg["cum_n"] = agg.groupby("nameDest")["n"].cumsum()
    agg["cum_s"] = agg.groupby("nameDest")["s"].cumsum()
    right = agg[["nameDest", "step", "cum_n", "cum_s"]].sort_values("step")

    def totals_as_of(steps: pd.Series) -> pd.DataFrame:
        # Keep pandas Series (not numpy) so nameDest dtype matches `right`.
        left = pd.DataFrame({"nameDest": df["nameDest"].reset_index(drop=True),
                             "key": steps.reset_index(drop=True).astype(right["step"].dtype),
                             "row": np.arange(len(df))}).sort_values("key")
        merged = pd.merge_asof(left, right, left_on="key", right_on="step",
                               by="nameDest", direction="backward")
        return merged.sort_values("row")[["cum_n", "cum_s"]].fillna(0).to_numpy()

    upto_prev = totals_as_of(df["step"] - 1)
    before_window = totals_as_of(df["step"] - window - 1)
    out["dest_txn_count_24h"] = (upto_prev[:, 0] - before_window[:, 0]).astype(int)
    out["dest_amount_sum_24h"] = upto_prev[:, 1] - before_window[:, 1]
    out["dest_seen_before"] = (upto_prev[:, 0] > 0).astype(int)
    return out


class DestHistory:
    """Online version for the API: call features() before update()."""

    def __init__(self, window: int = 24):
        self.window = window
        self._recent: dict[str, deque] = defaultdict(deque)  # (step, amount)
        self._first_step: dict[str, int] = {}

    @classmethod
    def from_frame(cls, df: pd.DataFrame, window: int = 24) -> "DestHistory":
        """Warm start from past transactions (columns nameDest, step, amount).

        Keeps every destination's first step and only the rows recent enough
        to fall inside the window of any step after df's last step.
        """
        hist = cls(window)
        hist._first_step = {str(k): int(v) for k, v in df.groupby("nameDest", observed=True)["step"].min().items()}
        recent = df[df["step"] > df["step"].max() - window].sort_values("step", kind="stable")
        for d, s, a in zip(recent["nameDest"], recent["step"], recent["amount"]):
            hist._recent[str(d)].append((int(s), float(a)))
        return hist

    @property
    def n_destinations(self) -> int:
        return len(self._first_step)

    def features(self, name_dest: str, step: int) -> dict[str, float]:
        lo = step - self.window
        amounts = [a for s, a in self._recent.get(name_dest, ()) if lo <= s < step]
        first = self._first_step.get(name_dest)
        return {
            "dest_txn_count_24h": len(amounts),
            "dest_amount_sum_24h": float(sum(amounts)),
            "dest_seen_before": int(first is not None and first < step),
        }

    def update(self, name_dest: str, step: int, amount: float) -> None:
        q = self._recent[name_dest]
        q.append((step, float(amount)))
        while q and q[0][0] < step - self.window:
            q.popleft()
        self._first_step.setdefault(name_dest, step)
