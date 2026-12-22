import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from conftest import make_paysim
from fraud.train import run

TX = {
    "step": 5, "type": "TRANSFER", "amount": 181.0,
    "nameOrig": "C1", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
    "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp / 'mlflow.db').as_posix()}")
    csv = tmp / "tx.csv"
    make_paysim(n=3000, n_steps=60, fraud_rate=0.1).to_csv(csv, index=False)
    run(csv, nrows=None, n_trials=2, model_dir=tmp / "models", report_dir=tmp / "reports")
    mp.undo()
    return tmp / "models"


@pytest.fixture
def app(model_dir):
    return create_app(model_dir)


@pytest.fixture
def client(app):
    return TestClient(app)


def test_health_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_trained_at"]


def test_score_fraud_type_returns_band(client):
    r = client.post("/score", json=TX)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["risk_score"] <= 1000
    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert len(body["reasons"]) <= 3
    assert body["latency_ms"] >= 0


def test_out_of_scope_type_approved(client):
    r = client.post("/score", json={**TX, "type": "PAYMENT"})
    assert r.status_code == 200
    body = r.json()
    assert body["risk_score"] == 0
    assert body["decision"] == "APPROVE"


@pytest.mark.parametrize("bad", [{"amount": -5}, {"amount": 0}, {"type": "BITCOIN"},
                                 {"oldbalanceOrg": -1}, {"step": 0}])
def test_invalid_input_422(client, bad):
    assert client.post("/score", json={**TX, **bad}).status_code == 422


def test_missing_model_503(tmp_path):
    client = TestClient(create_app(tmp_path / "empty"))
    assert client.get("/health").json()["model_loaded"] is False
    assert client.post("/score", json=TX).status_code == 503


def test_history_updates_between_calls(app, client):
    client.post("/score", json={**TX, "nameDest": "CX", "step": 5})
    assert app.state.history.features("CX", 6)["dest_txn_count_24h"] == 1
    # out-of-scope types are not part of the history (matches training)
    client.post("/score", json={**TX, "type": "PAYMENT", "nameDest": "CY", "step": 5})
    assert app.state.history.features("CY", 6)["dest_txn_count_24h"] == 0


def test_history_warm_started_from_training_data(model_dir):
    # synthetic destinations are named C90..C919; all appear in training data
    app = create_app(model_dir)
    assert app.state.history.features("C90", 10_000)["dest_seen_before"] == 1
    assert TestClient(app).get("/health").json()["history_destinations"] > 0


def test_concurrent_requests_same_dest(app):
    from concurrent.futures import ThreadPoolExecutor

    client = TestClient(app)
    payload = {**TX, "nameDest": "CZ", "step": 5}
    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(lambda _: client.post("/score", json=payload).status_code, range(400)))
    assert codes == [200] * 400
    assert app.state.history.features("CZ", 6)["dest_txn_count_24h"] == 400


def test_import_does_not_load_models():
    import importlib

    import api.main

    importlib.reload(api.main)
    assert not hasattr(api.main, "app")


def test_decisions_empty_on_new_log(client):
    assert client.get("/decisions").json() == []
    assert client.get("/stats").json()["total"] == 0


def test_decisions_and_stats_after_scoring(client):
    client.post("/score", json=TX)
    client.post("/score", json={**TX, "type": "PAYMENT"})
    decisions = client.get("/decisions").json()
    assert len(decisions) == 2
    assert decisions[0]["type"] == "PAYMENT"  # newest first
    assert decisions[1]["reasons"]
    assert set(decisions[1]) >= {"id", "ts", "step", "amount", "nameDest", "risk_score", "decision", "latency_ms"}
    stats = client.get("/stats").json()
    assert stats["total"] == 2
    assert stats["by_decision"]["APPROVE"] >= 1
    only = client.get("/decisions", params={"decision": "APPROVE", "limit": 1}).json()
    assert len(only) == 1 and only[0]["decision"] == "APPROVE"


def test_decisions_rejects_unknown_filter(client):
    assert client.get("/decisions", params={"decision": "MAYBE"}).status_code == 422


def test_drift_insufficient_data(client):
    body = client.get("/drift").json()
    assert body == {"status": "insufficient_data", "n": 0}


def test_drift_report_after_traffic(client):
    for i in range(3):
        client.post("/score", json={**TX, "amount": 100.0 + i, "step": 5 + i})
    client.post("/score", json={**TX, "type": "PAYMENT"})  # out of scope: not counted
    body = client.get("/drift", params={"min_samples": 2}).json()
    assert body["n"] == 3
    assert body["status"] in {"ok", "warn", "drift"}
    names = [f["feature"] for f in body["features"]]
    assert "amount" in names and "probability" in names
    assert body["status"] == max((f["status"] for f in body["features"]), key=["ok", "warn", "drift"].index)
