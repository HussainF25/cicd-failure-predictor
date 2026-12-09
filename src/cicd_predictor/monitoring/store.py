"""Prediction log (SQLite). Every prediction is stored with its inputs, latency and model
version; ground truth arrives later via /feedback, which enables live accuracy monitoring."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    run_id TEXT,
    repo TEXT,
    model_version TEXT,
    probability REAL,
    predicted INTEGER,
    latency_ms REAL,
    features TEXT,
    actual INTEGER,
    actual_cause TEXT,
    context TEXT
);
CREATE TABLE IF NOT EXISTS errors (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, endpoint TEXT, message TEXT);
"""


class PredictionStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(predictions)")}
            if "context" not in cols:   # upgrade databases created by older versions
                c.execute("ALTER TABLE predictions ADD COLUMN context TEXT")

    def _conn(self):
        return sqlite3.connect(self.path, timeout=10)

    def log(self, ts, run_id, repo, model_version, prob, pred, latency_ms, features: dict, context: dict | None = None) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO predictions (ts, run_id, repo, model_version, probability, predicted, latency_ms, features, context)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (ts, run_id, repo, str(model_version), prob, int(pred), latency_ms, json.dumps(features),
                 json.dumps(context or {})))
            return int(cur.lastrowid)

    def log_error(self, ts, endpoint, message):
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO errors (ts, endpoint, message) VALUES (?,?,?)", (ts, endpoint, message[:500]))

    def feedback(self, prediction_id: int | None, run_id: str | None, failed: bool, cause: str | None) -> int:
        with self._lock, self._conn() as c:
            if prediction_id is not None:
                cur = c.execute("UPDATE predictions SET actual=?, actual_cause=? WHERE id=?",
                                (int(failed), cause, prediction_id))
            else:
                cur = c.execute("UPDATE predictions SET actual=?, actual_cause=? WHERE run_id=?",
                                (int(failed), cause, str(run_id)))
            return cur.rowcount

    def predicted_for(self, prediction_id: int | None, run_id: str | None) -> list[tuple[int, dict]]:
        """(predicted label, run context) for the matching predictions."""
        with self._conn() as c:
            if prediction_id is not None:
                rows = c.execute("SELECT predicted, context FROM predictions WHERE id=?", (prediction_id,)).fetchall()
            else:
                rows = c.execute("SELECT predicted, context FROM predictions WHERE run_id=?", (str(run_id),)).fetchall()
            return [(int(r[0]), json.loads(r[1] or "{}")) for r in rows]

    def frame(self, limit: int = 5000) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(f"SELECT * FROM predictions ORDER BY id DESC LIMIT {int(limit)}", c)

    def errors(self, limit: int = 1000) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(f"SELECT * FROM errors ORDER BY id DESC LIMIT {int(limit)}", c)
