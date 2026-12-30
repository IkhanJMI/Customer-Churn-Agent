from datetime import date

import pytest

from churn_agent import db, evaluation, llm
from tests.test_agent import GOOD, FakeLLM


def test_wilson_interval():
    # Reference values for the standard Wilson score interval
    assert evaluation.wilson(49, 50) == pytest.approx([0.895, 0.996], abs=0.001)
    assert evaluation.wilson(0, 10) == pytest.approx([0.0, 0.278], abs=0.001)
    assert evaluation.wilson(10, 10) == pytest.approx([0.722, 1.0], abs=0.001)


def test_method_comparison():
    cases = [{"customer_id": i, "as_of": "x", "cause": "a"} for i in range(6)]
    right, wrong = {"cause": "a"}, {"cause": "b"}
    agent = {(i, "x"): right for i in range(6)}
    other = {(i, "x"): wrong if i < 5 else right for i in range(6)}
    r = evaluation._compare(cases, agent, other)
    assert r == {"only_agent_right": 5, "only_single_prompt_right": 0, "p_value": 0.062}


def test_cases_and_resuming(tmp_path):
    folder = evaluation.open_world("test", tmp_path)
    cases = evaluation.pick_cases(folder, "test")
    assert cases == evaluation.pick_cases(folder, "test") and len(cases) == 50
    assert len({c["customer_id"] for c in cases}) == 50

    # Each case must match the hidden answers: the problem is open, or there is none.
    conn = db.connect_simulator(folder)
    for c in cases:
        open_now = [r[0] for r in conn.execute(
            "SELECT cause FROM truth.episodes WHERE customer_id = ? AND onset_date < ? AND end_date > ?",
            (c["customer_id"], c["as_of"], c["as_of"]))]
        assert open_now == ([] if c["cause"] == "no_problem" else [c["cause"]])
        churn = conn.execute("SELECT churn_date FROM customers WHERE customer_id = ?", (c["customer_id"],)).fetchone()[0]
        assert churn is None or date.fromisoformat(churn) > date.fromisoformat(c["as_of"])
    conn.close()

    submit, look = [("submit_proposal", GOOD)], [("read_tickets", {})]
    stopped = evaluation.run("test", FakeLLM(submit, look, submit, submit, llm.QuotaExhausted("limit")), 3, tmp_path)
    assert stopped["cases"] == 1 and "limit" in stopped["stopped"]
    finished = evaluation.run("test", FakeLLM(look, submit, submit, look, submit), 3, tmp_path)
    assert finished["cases"] == 3 and not finished["stopped"]
