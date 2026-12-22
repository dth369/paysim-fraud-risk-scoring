"""Population Stability Index: has the live traffic moved away from what the model saw?

PSI = sum((cur% - ref%) * ln(cur% / ref%)) over bins cut at reference quantiles.
Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 significant drift.
"""
import numpy as np
import pandas as pd

_EPS = 1e-4  # floor for empty bins, avoids log(0) and division by zero


def _proportions(values: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(inner_edges, values, side="right")
    counts = np.bincount(idx, minlength=len(inner_edges) + 1)
    return np.clip(counts / max(len(values), 1), _EPS, None)


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    # Inner cut points at reference quantiles; the outer bins are open (-inf, inf),
    # so current values outside the reference range still land in a bin.
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    ref_p, cur_p = _proportions(reference, inner), _proportions(current, inner)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_status(value: float) -> str:
    if value < 0.1:
        return "ok"
    return "warn" if value <= 0.25 else "drift"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = [{"feature": c, "psi": psi(reference[c].to_numpy(), current[c].to_numpy())} for c in columns]
    report = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    report["status"] = report["psi"].map(psi_status)
    return report
