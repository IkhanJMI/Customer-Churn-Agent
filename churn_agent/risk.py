"""Trains the churn risk model on the app database and scores current customers."""
from datetime import timedelta
from pathlib import Path

import joblib
import pandas as pd

from . import db, features, modeling, simulator

MODEL_FILE = "risk_model.joblib"


def model_path(path=None) -> Path:
    return db.data_dir(path) / MODEL_FILE


def train(path=None) -> dict:
    """Evaluate with a time split, then refit the chosen model on all labelled dates."""
    conn = db.connect_readonly(path)
    tables = features.load_tables(conn)
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    conn.close()

    dates = features.snapshot_dates(meta["first_date"], meta["last_date"])
    if not dates:
        raise ValueError("Not enough history to train. Create more days of data.")
    snapshots = {d: features.snapshot(tables, d) for d in dates}
    report = modeling.evaluate(snapshots, features.HORIZON_DAYS, "days_since_active", n_test=4, n_validation=4)

    x, y = modeling.stack(snapshots, dates)
    model = modeling.candidates()[report["selected"]].fit(x, y)
    joblib.dump({"model": model, "columns": list(x.columns), "report": report,
                 "data_through": meta["last_date"]}, model_path(path))
    return report


def score(conn, path=None) -> pd.DataFrame:
    """Score every active customer using all data so far, and save the result.

    `conn` must be writable. Scoring the same day again replaces that day's scores.
    """
    saved = joblib.load(model_path(path))
    last = simulator.last_date(conn)
    as_of = last + timedelta(days=1)
    x = features.build_features(features.load_tables(conn, as_of), as_of)
    result = pd.DataFrame({"risk": saved["model"].predict_proba(x[saved["columns"]])[:, 1]}, index=x.index)
    result = result.sort_values("risk", ascending=False, kind="stable")
    result["risk_rank"] = range(1, len(result) + 1)

    conn.execute(db.RISK_SCHEMA)  # databases made before this table existed
    with conn:
        conn.execute("DELETE FROM main.risk_scores WHERE score_date = ?", (last.isoformat(),))
        conn.executemany(
            "INSERT INTO main.risk_scores (customer_id, score_date, risk, risk_rank) VALUES (?, ?, ?, ?)",
            [(int(i), last.isoformat(), float(r.risk), int(r.risk_rank)) for i, r in result.iterrows()])
    return result
