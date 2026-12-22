from fraud.decision_log import DecisionLog


def rec(i, decision="APPROVE", step=1, features=None, latency=10.0):
    return {
        "step": step, "type": "TRANSFER", "amount": 100.0 + i, "nameOrig": f"C{i}", "nameDest": "D1",
        "risk_score": i, "probability": i / 1000, "decision": decision,
        "reasons": [{"feature": "amount", "value": 1.0, "impact": 0.5}],
        "features": features if features is not None else {"amount": 100.0 + i},
        "latency_ms": latency,
    }


def test_recent_newest_first_and_filter():
    log = DecisionLog()
    log.write(rec(1, "APPROVE"))
    log.write(rec(2, "REVIEW"))
    log.write(rec(3, "BLOCK"))
    recent = log.recent(2)
    assert [r["risk_score"] for r in recent] == [3, 2]
    assert recent[0]["reasons"][0]["feature"] == "amount"
    assert "ts" in recent[0] and "id" in recent[0]
    assert [r["decision"] for r in log.recent(10, decision="REVIEW")] == ["REVIEW"]


def test_stats_empty():
    s = DecisionLog().stats()
    assert s["total"] == 0
    assert s["flag_rate"] == 0.0
    assert s["p95_latency_ms"] is None
    assert s["by_decision"] == {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0}
    assert s["by_step"] == []


def test_stats_counts():
    log = DecisionLog()
    log.write(rec(1, "APPROVE", step=1))
    log.write(rec(2, "REVIEW", step=1))
    log.write(rec(3, "BLOCK", step=2))
    log.write(rec(4, "APPROVE", step=2))
    s = log.stats()
    assert s["total"] == 4
    assert s["by_decision"] == {"APPROVE": 2, "REVIEW": 1, "BLOCK": 1}
    assert s["flag_rate"] == 0.5
    assert s["by_step"] == [{"step": 1, "total": 2, "flagged": 1}, {"step": 2, "total": 2, "flagged": 1}]
    assert s["p95_latency_ms"] == 10.0


def test_features_frame_skips_out_of_scope():
    log = DecisionLog()
    log.write(rec(1, features={"amount": 1.0, "hour": 3}))
    log.write(rec(2, features={}))  # out-of-scope type: no features
    frame = log.features_frame()
    assert len(frame) == 1
    assert list(frame.columns) == ["amount", "hour"]


def test_persists_to_file(tmp_path):
    path = tmp_path / "d.db"
    DecisionLog(path).write(rec(1))
    assert DecisionLog(path).stats()["total"] == 1
