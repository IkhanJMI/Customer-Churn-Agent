from datetime import date, timedelta

import pandas as pd
import pytest

from churn_agent import db, llm, risk, simulator, workflow
from tests.test_agent import GOOD, FakeLLM

START = date(2026, 1, 1)


@pytest.fixture
def conn(tmp_path):
    conn = db.create(tmp_path)
    simulator.initialise(conn, 60, START, seed=9)
    simulator.advance_to(conn, START + timedelta(days=69))
    today = simulator.last_date(conn).isoformat()
    active = [r[0] for r in conn.execute("SELECT customer_id FROM customers WHERE status = 'active'")]
    conn.executemany("INSERT INTO risk_scores VALUES (?, ?, ?, ?)",
                     [(c, today, 0.9 - i * 0.01, i + 1) for i, c in enumerate(active)])
    conn.commit()
    yield conn
    conn.close()


def propose(conn, customer_id, action="priority_support"):
    with conn:
        return conn.execute("INSERT INTO actions (customer_id, action_type, reason, proposed_date)"
                            " VALUES (?, ?, 'r', ?)",
                            (customer_id, action, simulator.last_date(conn).isoformat())).lastrowid


def good_turns(n):
    return [turn for _ in range(n) for turn in ([("read_tickets", {})], [("submit_proposal", GOOD)])]


def test_investigations_are_saved_and_not_repeated(conn, tmp_path):
    first = workflow.choose_customers(conn)
    assert workflow.investigate_customers(conn, [FakeLLM(*good_turns(5))], tmp_path) == (5, "")
    rows = conn.execute("SELECT * FROM investigations").fetchall()
    assert [r["customer_id"] for r in rows] == [c for c, _ in first]
    assert conn.execute("SELECT COUNT(*) FROM actions WHERE status = 'proposed'").fetchone()[0] == 5
    assert not {c for c, _ in workflow.choose_customers(conn)} & {c for c, _ in first}


def test_quota_stop_keeps_finished_work_and_continues_later(conn, tmp_path):
    first = [c for c, _ in workflow.choose_customers(conn)]
    done, problem = workflow.investigate_customers(
        conn, [FakeLLM(*good_turns(2), llm.QuotaExhausted("limit reached"))], tmp_path)
    assert done == 2 and "limit reached" in problem
    assert [c for c, _ in workflow.choose_customers(conn)][:3] == first[2:]


def test_failed_investigation_makes_no_proposal(conn, tmp_path):
    assert workflow.investigate_customers(conn, [FakeLLM(*["hmm"] * 6)], tmp_path, limit=1)[0] == 1
    assert conn.execute("SELECT error FROM investigations").fetchone()[0]
    assert conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0


def test_decisions(conn):
    ids = [propose(conn, c) for c in range(1, 201)]
    statuses = [workflow.decide(conn, i, approve=True) for i in ids]
    assert set(statuses) == {"approved", "held_out"}
    assert 0.1 < statuses.count("held_out") / len(ids) < 0.3
    with pytest.raises(ValueError):
        workflow.decide(conn, ids[0], approve=False)
    assert workflow.decide(conn, propose(conn, 1), approve=False) == "rejected"
    assert all(workflow.decide(conn, propose(conn, 1, "do_nothing"), approve=True) == "approved" for _ in range(20))


def test_outcomes_are_recorded_on_day_30(conn):
    today = simulator.last_date(conn)
    a, b, c = (propose(conn, i) for i in (1, 2, 3))
    with conn:
        conn.execute("UPDATE actions SET status = 'approved', decided_date = ? WHERE action_id IN (?, ?)",
                     (today.isoformat(), a, b))
        conn.execute("UPDATE actions SET status = 'held_out', decided_date = ? WHERE action_id = ?",
                     (today.isoformat(), c))

    def move_to(days):
        with conn:
            conn.execute("UPDATE meta SET value = ? WHERE key = 'last_date'",
                         ((today + timedelta(days=days)).isoformat(),))
    with conn:
        conn.execute("UPDATE customers SET status = 'active', churn_date = NULL WHERE customer_id IN (1, 3)")
        conn.execute("UPDATE customers SET churn_date = ? WHERE customer_id = 2",
                     ((today + timedelta(days=5)).isoformat(),))
    move_to(29)
    assert workflow.check_outcomes(conn) == 0
    move_to(35)
    assert workflow.check_outcomes(conn) == 3 and workflow.check_outcomes(conn) == 0
    assert workflow.outcome_summary(conn) == {"contacted": [1, 2], "held_out": [1, 1]}


def test_nightly_records_its_run(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(risk, "model_path", lambda path=None: tmp_path)  # any file that exists
    monkeypatch.setattr(risk, "score", lambda c, path=None: pd.DataFrame({"risk": [0.5]}))
    until = simulator.last_date(conn) + timedelta(days=2)
    r = workflow.nightly(tmp_path, until, [FakeLLM(llm.QuotaExhausted("limit reached"))])
    assert r["days_added"] == 2 and r["scored"] == 1
    run = conn.execute("SELECT * FROM runs").fetchone()
    assert run["finished_at"] and run["days_added"] == 2 and run["message"] == r["message"]
