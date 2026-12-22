"""Metrics, thresholds and the risk score.

Accuracy is useless here (predicting "never fraud" scores 99.8%), so we
use PR-AUC and recall at a fixed precision, and pick thresholds by cost.
"""
from typing import Literal

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraud.config import REVIEW_COST

Decision = Literal["APPROVE", "REVIEW", "BLOCK"]


def pr_auc(y, p) -> float:
    return float(average_precision_score(y, p))


def recall_at_precision(y, p, min_precision: float = 0.90) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def _sorted_cums(y, p, weights):
    """Sort ascending by p; return p_sorted and prefix sums of weights.

    Rows with p < t are exactly the first searchsorted(p_sorted, t) rows.
    """
    order = np.argsort(p, kind="stable")
    p_sorted = np.asarray(p, dtype=float)[order]
    cums = [np.concatenate([[0.0], np.cumsum(np.asarray(w, dtype=float)[order])]) for w in weights]
    return p_sorted, cums


def _candidates(p_sorted: np.ndarray, max_candidates: int = 1000) -> np.ndarray:
    uniq = np.unique(p_sorted)
    if len(uniq) > max_candidates:
        uniq = np.unique(np.quantile(p_sorted, np.linspace(0, 1, max_candidates)))
    # last candidate flags nothing
    return np.append(uniq, np.nextafter(p_sorted[-1], np.inf))


def cost_optimal_threshold(y, p, amount, review_cost: float = REVIEW_COST) -> float:
    """Threshold minimising: missed fraud amount + review_cost * false alarms."""
    y = np.asarray(y)
    p_sorted, (fraud_amt, neg) = _sorted_cums(y, p, [np.where(y == 1, amount, 0.0), y == 0])
    t = _candidates(p_sorted)
    idx = np.searchsorted(p_sorted, t, side="left")  # rows below threshold
    cost = fraud_amt[idx] + review_cost * (neg[-1] - neg[idx])
    return float(t[np.argmin(cost)])


def precision_threshold(y, p, min_precision: float = 0.95) -> float:
    """Lowest threshold whose flagged set has precision >= min_precision; 1.0 if none."""
    y = np.asarray(y)
    p_sorted, (pos,) = _sorted_cums(y, p, [y == 1])
    t = _candidates(p_sorted)[:-1]
    idx = np.searchsorted(p_sorted, t, side="left")
    flagged = len(p_sorted) - idx
    precision = (pos[-1] - pos[idx]) / flagged
    ok = precision >= min_precision
    return float(t[ok].min()) if ok.any() else 1.0


def to_risk_score(p):
    """Probability -> integer score 0..1000."""
    score = np.clip(np.round(np.asarray(p, dtype=float) * 1000), 0, 1000).astype(int)
    return int(score) if score.ndim == 0 else score


def decide(p: float, review_threshold: float, block_threshold: float) -> Decision:
    if p >= block_threshold:
        return "BLOCK"
    if p >= review_threshold:
        return "REVIEW"
    return "APPROVE"
