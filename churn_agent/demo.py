"""Builds a separate demo database with 90 days of finished history.

It needs no API key: fixed rules do the investigating and every proposal is
approved automatically, so there are outcomes to look at straight away.
"""
from datetime import date, timedelta

from . import db, risk, simulator, workflow

HISTORY, REPLAY, STEP = 365, 91, 7


def build(end: date | None = None, customers=500) -> dict:
    folder = db.data_dir() / "demo"
    end = end or date.today()
    conn = db.create(folder, overwrite=True)
    simulator.initialise(conn, customers, end - timedelta(days=HISTORY + REPLAY - 1), seed=42)
    simulator.advance_to(conn, end - timedelta(days=REPLAY))
    conn.close()
    risk.train(folder)
    for back in range(REPLAY - STEP, -1, -STEP):  # one round a week
        conn = db.connect_simulator(folder)
        simulator.advance_to(conn, end - timedelta(days=back))
        workflow.check_outcomes(conn)
        risk.score(conn, folder)
        workflow.investigate_customers(conn, [], folder, limit=15)
        if back:  # leave the final round for you to decide
            for r in conn.execute("SELECT action_id FROM actions WHERE status = 'proposed'").fetchall():
                workflow.decide(conn, r["action_id"], approve=True)
        conn.close()
    conn = db.connect_readonly(folder)
    summary = workflow.outcome_summary(conn)
    conn.close()
    return summary
