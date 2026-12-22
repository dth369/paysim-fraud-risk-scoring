"""Append-only log of every scoring decision (SQLite), read by the dashboard and drift check."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DECISIONS = ("APPROVE", "REVIEW", "BLOCK")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    step INTEGER, type TEXT, amount REAL, nameOrig TEXT, nameDest TEXT,
    risk_score INTEGER, probability REAL, decision TEXT,
    reasons TEXT, features TEXT, latency_ms REAL
)
"""
_COLUMNS = ["step", "type", "amount", "nameOrig", "nameDest", "risk_score", "probability",
            "decision", "reasons", "features", "latency_ms"]


class DecisionLog:
    """One shared connection guarded by a lock; `:memory:` (default) for tests."""

    def __init__(self, path: Path | str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._con.execute(_SCHEMA)
            self._con.commit()

    def write(self, record: dict) -> None:
        row = {**record, "reasons": json.dumps(record["reasons"]), "features": json.dumps(record["features"])}
        with self._lock:
            self._con.execute(
                f"INSERT INTO decisions (ts, {', '.join(_COLUMNS)}) VALUES (?, {', '.join('?' * len(_COLUMNS))})",
                [datetime.now(timezone.utc).isoformat(timespec="milliseconds")] + [row[c] for c in _COLUMNS],
            )
            self._con.commit()

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._con.execute(sql, params).fetchall()

    def recent(self, limit: int = 100, decision: str | None = None) -> list[dict]:
        where, params = ("WHERE decision = ?", (decision,)) if decision else ("", ())
        rows = self._query(f"SELECT * FROM decisions {where} ORDER BY id DESC LIMIT ?", (*params, limit))
        out = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"])
            d.pop("features")
            out.append(d)
        return out

    def stats(self) -> dict:
        counts = dict(self._query("SELECT decision, COUNT(*) FROM decisions GROUP BY decision"))
        by_decision = {d: int(counts.get(d, 0)) for d in DECISIONS}
        total = sum(by_decision.values())
        latencies = [r[0] for r in self._query("SELECT latency_ms FROM decisions ORDER BY id DESC LIMIT 10000")]
        by_step = self._query(
            "SELECT step, COUNT(*) AS total, SUM(decision != 'APPROVE') AS flagged "
            "FROM decisions GROUP BY step ORDER BY step")
        return {
            "total": total,
            "by_decision": by_decision,
            "flag_rate": (by_decision["REVIEW"] + by_decision["BLOCK"]) / total if total else 0.0,
            "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "by_step": [{"step": r["step"], "total": r["total"], "flagged": r["flagged"]} for r in by_step],
        }

    def features_frame(self, limit: int = 5000) -> pd.DataFrame:
        """Feature values of the most recent in-scope decisions (for drift)."""
        rows = self._query("SELECT features FROM decisions WHERE features != '{}' ORDER BY id DESC LIMIT ?", (limit,))
        return pd.DataFrame([json.loads(r[0]) for r in rows])
