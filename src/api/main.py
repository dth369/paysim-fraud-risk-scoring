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
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraud.config import FRAUD_TYPES, MODEL_DIR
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

    def score(self, tx: Transaction, history: DestHistory) -> tuple[float, list[dict]]:
        row = add_stateless_features(pd.DataFrame([tx.model_dump()]))
        for name, value in history.features(tx.nameDest, tx.step).items():
            row[name] = value
        row["iso_score"] = -self.iso.score_samples(row[self.meta["base_features"]].astype(float))
        X = row[self.meta["features"]].astype(float)
        p = float(self.model.predict_proba(X)[0, 1])
        return p, self.explainer.top_reasons(X)


def create_app(model_dir: Path) -> FastAPI:
    app = FastAPI(title="PaySim Fraud Risk Scoring", version="1.0")
    history_path = model_dir / "history.joblib"
    app.state.history = joblib.load(history_path) if history_path.exists() else DestHistory()
    app.state.scorer = Scorer(model_dir) if (model_dir / "model.joblib").exists() else None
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
            p, reasons = 0.0, [{"feature": "type", "value": 0.0, "impact": 0.0}]
            decision = "APPROVE"
        else:
            with app.state.lock:
                p, reasons = scorer.score(tx, app.state.history)
                # Update only after scoring: a transaction never sees itself.
                app.state.history.update(tx.nameDest, tx.step, tx.amount)
            decision = decide(p, scorer.meta["review_threshold"], scorer.meta["block_threshold"])

        return ScoreResponse(
            risk_score=to_risk_score(p), probability=p, decision=decision, reasons=reasons,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    return app


def create_default_app() -> FastAPI:
    """Factory for uvicorn --factory: nothing is loaded at import time."""
    return create_app(Path(os.environ.get("MODEL_DIR", MODEL_DIR)))
