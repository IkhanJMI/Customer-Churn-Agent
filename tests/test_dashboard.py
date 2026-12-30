from datetime import date, timedelta
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from churn_agent import db, simulator, workflow
from tests.test_agent import GOOD, FakeLLM

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_without_data_it_explains_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DATA_DIR", str(tmp_path))
    page = AppTest.from_file(APP, default_timeout=60).run()
    assert not page.exception
    assert "churn_agent demo" in page.code[0].value


@pytest.fixture
def two_proposals(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DATA_DIR", str(tmp_path))
    conn = db.create(tmp_path)
    simulator.initialise(conn, 30, date(2026, 1, 1), seed=2)
    simulator.advance_to(conn, date(2026, 1, 1) + timedelta(days=64))
    today = simulator.last_date(conn).isoformat()
    conn.executemany("INSERT INTO risk_scores VALUES (?, ?, ?, ?)", [(1, today, 0.8, 1), (2, today, 0.2, 2), (3, today, 0.05, 3)])
    conn.commit()
    turns = [[("read_tickets", {})], [("submit_proposal", GOOD)]] * 2
    assert workflow.investigate_customers(conn, [FakeLLM(*turns)], tmp_path) == (2, "")
    conn.close()
    return tmp_path


def test_risk_list(two_proposals):
    page = AppTest.from_file(APP, default_timeout=60).run()
    assert not page.exception
    assert [m.value for m in page.metric][1:] == ["1", page.metric[2].value, "2"]
    shown = page.dataframe[0].value
    assert list(shown.risk_rank) == [1, 2, 3]
    assert list(shown.cause) == ["Product issues", "Product issues", "Not investigated"]
    assert shown.action_type.iloc[2] == "—" and shown.status.iloc[2] == "—"


def test_approve_and_reject_buttons(two_proposals, monkeypatch):
    def open_approvals(pages):
        page = next(p for p in pages if p.title == "Approvals")
        page._can_be_called = True  # Streamlit's test tool cannot switch pages by itself
        return page

    monkeypatch.setattr(st, "navigation", open_approvals)
    page = AppTest.from_file(APP, default_timeout=60).run()
    assert [b.label for b in page.button] == ["Approve", "Reject"] * 2
    page.button[0].click().run()
    assert not page.exception and len(page.button) == 2
    page.button[1].click().run()
    assert not page.exception and len(page.button) == 0
    conn = db.connect_readonly(two_proposals)
    statuses = sorted(r[0] for r in conn.execute("SELECT status FROM actions"))
    conn.close()
    assert statuses[1] == "rejected" and statuses[0] in ("approved", "held_out")
