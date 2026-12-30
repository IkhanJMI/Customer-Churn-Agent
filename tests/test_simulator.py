import sqlite3
from datetime import date, timedelta

import pytest

from churn_agent import db, simulator

START = date(2026, 1, 1)


def build(folder, customers=200, days=120, seed=7):
    conn = db.create(folder)
    simulator.initialise(conn, customers, START, seed)
    simulator.advance_to(conn, START + timedelta(days=days - 1))
    return conn


def dump(conn, where=""):
    tables = ["main.customers", "main.events", "main.payments", "main.tickets", "truth.episodes"]
    return {t: [tuple(r)[1:] for r in conn.execute(f"SELECT * FROM {t} {where}")] for t in tables}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("world")
    conn = build(folder)
    yield folder, conn
    conn.close()


def test_day_by_day_equals_all_at_once(world, tmp_path):
    conn = build(tmp_path, days=1)
    for i in range(1, 120):
        assert simulator.advance_to(conn, START + timedelta(days=i)) == 1
    assert dump(conn) == dump(world[1])
    conn.close()


def test_rerunning_the_same_day_adds_nothing(world):
    conn = world[1]
    before = dump(conn)
    assert simulator.advance_to(conn, simulator.last_date(conn)) == 0
    assert dump(conn) == before


def test_nothing_happens_after_churn_or_before_signup(world):
    conn = world[1]
    assert conn.execute("SELECT COUNT(*) FROM customers WHERE status = 'churned'").fetchone()[0] > 10
    for table, column in (("events", "ts"), ("payments", "payment_date"), ("tickets", "created_date")):
        bad = conn.execute(
            f"SELECT COUNT(*) FROM {table} t JOIN customers c USING (customer_id)"
            f" WHERE date(t.{column}) > c.churn_date OR date(t.{column}) < c.signup_date").fetchone()[0]
        assert bad == 0, table


def test_agent_connection_is_readonly_and_cannot_see_truth(world):
    conn = db.connect_readonly(world[0])
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert tables == {"meta", "customers", "events", "payments", "tickets", "actions", "risk_scores",
                      "investigations", "action_outcomes", "runs"}
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM customers")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT * FROM truth.episodes")
    conn.close()


def test_create_refuses_to_overwrite(world):
    with pytest.raises(FileExistsError):
        db.create(world[0])


@pytest.mark.parametrize("response,matching,expected", [
    ("persuadable", True, "recovered"),
    ("persuadable", False, "churned"),
    ("persuadable", None, "churned"),
    ("sure_thing", None, "recovered"),
    ("lost_cause", True, "churned"),
    ("sleeping_dog", None, "recovered"),
    ("sleeping_dog", True, "churned"),
])
def test_response_types(tmp_path, response, matching, expected):
    """matching: True = right action, False = wrong action, None = not contacted."""
    conn = db.create(tmp_path)
    simulator.initialise(conn, 1, START, seed=1)
    conn.execute("INSERT INTO truth.episodes (customer_id, cause, response_type, onset_date, end_date)"
                 " VALUES (1, 'product_issues', ?, '2026-01-01', '2026-01-10')", (response,))
    if matching is not None:
        action = "priority_support" if matching else "plan_or_discount_offer"
        conn.execute("INSERT INTO actions (customer_id, action_type, reason, proposed_date, status, decided_date)"
                     " VALUES (1, ?, 'test', '2026-01-04', 'approved', '2026-01-05')", (action,))
    conn.commit()
    simulator.advance_to(conn, date(2026, 1, 10))
    assert conn.execute("SELECT outcome FROM truth.episodes WHERE episode_id = 1").fetchone()[0] == expected
    status = conn.execute("SELECT status FROM customers WHERE customer_id = 1").fetchone()[0]
    assert status == ("churned" if expected == "churned" else "active")
    conn.close()


def test_action_on_one_customer_leaves_others_unchanged(world, tmp_path):
    base = world[1]
    episode = base.execute(
        "SELECT * FROM truth.episodes WHERE response_type = 'persuadable' AND outcome = 'churned'"
        " AND cause != 'poor_onboarding' LIMIT 1").fetchone()
    cid, onset = episode["customer_id"], date.fromisoformat(episode["onset_date"])
    conn = build(tmp_path, days=(onset - START).days + 4)
    conn.execute("INSERT INTO actions (customer_id, action_type, reason, proposed_date, status, decided_date)"
                 " VALUES (?, ?, 'test', ?, 'approved', ?)",
                 (cid, simulator.ACTION_FOR_CAUSE[episode["cause"]],
                  (onset + timedelta(days=3)).isoformat(), (onset + timedelta(days=3)).isoformat()))
    conn.commit()
    simulator.advance_to(conn, simulator.last_date(base))
    assert conn.execute("SELECT outcome FROM truth.episodes WHERE customer_id = ? AND onset_date = ?",
                        (cid, episode["onset_date"])).fetchone()[0] == "recovered"
    others = f"WHERE customer_id != {cid}"
    assert dump(conn, others) == dump(base, others)
    conn.close()


def test_rebuild_clears_files_from_an_interrupted_run(tmp_path):
    db.create(tmp_path).close()
    (tmp_path / "app.db-journal").write_bytes(b"left over")
    conn = db.create(tmp_path, overwrite=True)
    assert not (tmp_path / "app.db-journal").exists()
    assert conn.execute("PRAGMA main.integrity_check").fetchone()[0] == "ok"
    conn.close()
