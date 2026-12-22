"""Fraud risk scoring API.

Run (from the project root):  uvicorn api.main:create_default_app --factory --app-dir src
"""
import json
import os
import threading
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fraud.config import FRAUD_TYPES, MODEL_DIR, ROOT
from fraud.decision_log import DecisionLog
from fraud.drift import drift_report
from fraud.evaluate import decide, to_risk_score
from fraud.explain import Explainer
from fraud.features import add_stateless_features
from fraud.history import DestHistory


class Transaction(BaseModel):
    step: int = Field(ge=1, description="Hour of the simulation (1 step = 1 hour)")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(gt=0)
    nameOrig: str
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    nameDest: str
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)


class Reason(BaseModel):
    feature: str
    value: float
    impact: float


class ScoreResponse(BaseModel):
    risk_score: int
    probability: float
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    reasons: list[Reason]
    latency_ms: float


class DecisionRecord(BaseModel):
    id: int
    ts: str
    step: int
    type: str
    amount: float
    nameOrig: str
    nameDest: str
    risk_score: int
    probability: float
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    reasons: list[Reason]
    latency_ms: float


class Scorer:
    """Model artifacts written by fraud.train.

    joblib unpickles code: only load artifacts this project's own training
    produced (MODEL_DIR is baked into the image), never user uploads.
    """

    def __init__(self, model_dir: Path):
        self.model = joblib.load(model_dir / "model.joblib")
        self.iso = joblib.load(model_dir / "iso.joblib")
        self.meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.explainer = Explainer(self.model)

    def score(self, tx: Transaction, history: DestHistory) -> tuple[float, list[dict], dict]:
        """Return (probability, top reasons, feature values used)."""
        row = add_stateless_features(pd.DataFrame([tx.model_dump()]))
        for name, value in history.features(tx.nameDest, tx.step).items():
            row[name] = value
        row["iso_score"] = -self.iso.score_samples(row[self.meta["base_features"]].astype(float))
        X = row[self.meta["features"]].astype(float)
        p = float(self.model.predict_proba(X)[0, 1])
        return p, self.explainer.top_reasons(X), X.iloc[0].to_dict()


def create_app(model_dir: Path, decision_db: Path | str = ":memory:") -> FastAPI:
    app = FastAPI(title="PaySim Fraud Risk Scoring", version="1.0")
    app.state.log = DecisionLog(decision_db)
    history_path = model_dir / "history.joblib"
    app.state.history = joblib.load(history_path) if history_path.exists() else DestHistory()
    app.state.scorer = Scorer(model_dir) if (model_dir / "model.joblib").exists() else None
    reference_path = model_dir / "reference.joblib"
    app.state.reference = None
    if reference_path.exists():
        ref = joblib.load(reference_path)
        app.state.reference = pd.DataFrame(ref["values"], columns=ref["columns"])
    # read history -> score -> update history must be atomic per request
    app.state.lock = threading.Lock()

    @app.get("/health")
    def health() -> dict:
        scorer = app.state.scorer
        return {
            "status": "ok",
            "model_loaded": scorer is not None,
            "model_trained_at": scorer.meta["trained_at"] if scorer else None,
            "history_destinations": app.state.history.n_destinations,
        }

    @app.post("/score", response_model=ScoreResponse)
    def score(tx: Transaction) -> ScoreResponse:
        start = time.perf_counter()
        scorer: Scorer | None = app.state.scorer
        if scorer is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        if tx.type not in FRAUD_TYPES:
            # No fraud ever observed for these types (EDA); not part of history either.
            p, reasons, features = 0.0, [{"feature": "type", "value": 0.0, "impact": 0.0}], {}
            decision = "APPROVE"
        else:
            with app.state.lock:
                p, reasons, features = scorer.score(tx, app.state.history)
                features["probability"] = p  # model output is monitored for drift too
                # Update only after scoring: a transaction never sees itself.
                app.state.history.update(tx.nameDest, tx.step, tx.amount)
            decision = decide(p, scorer.meta["review_threshold"], scorer.meta["block_threshold"])

        response = ScoreResponse(
            risk_score=to_risk_score(p), probability=p, decision=decision, reasons=reasons,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        app.state.log.write({
            **tx.model_dump(include={"step", "type", "amount", "nameOrig", "nameDest"}),
            **response.model_dump(), "features": features,
        })
        return response

    @app.get("/decisions", response_model=list[DecisionRecord])
    def decisions(limit: int = Query(100, ge=1, le=1000),
                  decision: Literal["APPROVE", "REVIEW", "BLOCK"] | None = None) -> list[dict]:
        return app.state.log.recent(limit, decision)

    @app.get("/stats")
    def stats() -> dict:
        return app.state.log.stats()

    @app.get("/drift")
    def drift(limit: int = Query(5000, ge=1, le=50_000), min_samples: int = Query(500, ge=1)) -> dict:
        """PSI of recent in-scope traffic vs the training-time reference sample."""
        current = app.state.log.features_frame(limit)
        n = len(current)
        if n < min_samples:
            return {"status": "insufficient_data", "n": n}
        if app.state.reference is None:
            return {"status": "no_reference", "n": n}
        columns = [c for c in app.state.reference.columns if c in current.columns]
        report = drift_report(app.state.reference, current, columns)
        worst = max(report["status"], key=["ok", "warn", "drift"].index)
        return {"status": worst, "n": n, "features": report.to_dict(orient="records")}

    return app


def create_default_app() -> FastAPI:
    """Factory for uvicorn --factory: nothing is loaded at import time."""
    return create_app(Path(os.environ.get("MODEL_DIR", MODEL_DIR)),
                      os.environ.get("DECISION_DB", str(ROOT / "decisions.db")))
