import numpy as np

from fraud.evaluate import (
    cost_optimal_threshold, decide, pr_auc, precision_threshold,
    recall_at_precision, to_risk_score,
)


def test_risk_score_bounds():
    assert to_risk_score(0.0) == 0
    assert to_risk_score(1.0) == 1000
    assert to_risk_score(0.1234) == 123
    assert to_risk_score(np.array([0.0, 0.5, 1.0])).tolist() == [0, 500, 1000]


def test_decide_bands():
    assert decide(0.1, review_threshold=0.3, block_threshold=0.8) == "APPROVE"
    assert decide(0.3, review_threshold=0.3, block_threshold=0.8) == "REVIEW"
    assert decide(0.8, review_threshold=0.3, block_threshold=0.8) == "BLOCK"


def test_cost_threshold_prefers_catching_big_fraud():
    y = np.array([1, 0, 0])
    p = np.array([0.6, 0.5, 0.1])
    amount = np.array([10000.0, 1.0, 1.0])
    t = cost_optimal_threshold(y, p, amount, review_cost=50)
    assert 0.5 < t <= 0.6


def test_cost_threshold_ignores_tiny_fraud_when_reviews_cost_more():
    # Catching a 10-unit fraud would require 2 false alarms at 50 each.
    y = np.array([0, 0, 1])
    p = np.array([0.9, 0.8, 0.7])
    amount = np.array([1.0, 1.0, 10.0])
    t = cost_optimal_threshold(y, p, amount, review_cost=50)
    assert t > 0.9


def test_recall_at_precision_perfect():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert recall_at_precision(y, p, 0.90) == 1.0
    assert pr_auc(y, p) == 1.0


def test_precision_threshold():
    y = np.array([0, 1, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.5, 0.7, 0.9])
    # lowest threshold with precision >= 0.95 is 0.7 (top 2 are both fraud)
    assert precision_threshold(y, p, 0.95) == 0.7
    assert precision_threshold(np.array([0, 0]), np.array([0.2, 0.9]), 0.95) == 1.0
