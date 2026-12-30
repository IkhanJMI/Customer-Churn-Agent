import json
import sqlite3
import threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from churn_agent import agent, db, features, llm, simulator
from churn_agent.tools import TOOL_NAMES, Toolbox

START = date(2026, 1, 1)
GOOD = {"cause": "product_issues", "action": "priority_support", "confidence": "high", "summary": "Errors.",
        "evidence": [{"tool": "read_tickets", "finding": "Two tickets about errors"}]}


class FakeLLM:
    """Replays scripted turns. A turn is a list of (tool name, arguments), or plain text."""
    provider, model = "fake", "fake"

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def complete(self, messages, tools):
        self.seen.append((json.loads(json.dumps(messages)), [t["function"]["name"] for t in tools]))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            return {"content": turn}, {"input": 10, "output": 1}
        return {"tool_calls": [{"id": f"c{i}", "type": "function", "function": {
            "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
            for i, (name, args) in enumerate(turn)]}, {"input": 10, "output": 1}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("agent")
    conn = db.create(folder)
    simulator.initialise(conn, 80, START, seed=5)
    simulator.advance_to(conn, START + timedelta(days=99))
    conn.close()
    conn = db.connect_readonly(folder)
    yield conn
    conn.close()


@pytest.fixture
def box(world):
    as_of = START + timedelta(days=70)
    x = features.build_features(features.load_tables(world), as_of)
    return Toolbox(world, x.index[0], as_of, x)


def test_agent_uses_tools_then_submits(box):
    fake = FakeLLM([("read_tickets", {}), ("get_usage_trend", {"weeks": 3})], [("submit_proposal", GOOD)])
    result = agent.run_agent(fake, box)
    assert result.proposal == GOOD and result.error == "" and result.calls == 2
    assert [t["type"] for t in result.trace] == ["tool", "tool", "proposal"]
    replies = [m for m in fake.seen[1][0] if m["role"] == "tool"]
    assert len(replies) == 2 and len(json.loads(replies[1]["content"])["weeks"]) == 3


def test_invalid_proposals_are_sent_back(box):
    uncited = {**GOOD, "evidence": [{"tool": "get_payments", "finding": "made up"}]}
    fake = FakeLLM([("read_tickets", {})], [("submit_proposal", "{not json")], [("submit_proposal", uncited)],
                   [("submit_proposal", {**GOOD, "action": "delete_account"})], [("submit_proposal", GOOD)])
    result = agent.run_agent(fake, box)
    assert result.proposal == GOOD
    assert [t["type"] for t in result.trace].count("rejected") == 3


def test_agent_stops_at_the_step_limit(box):
    fake = FakeLLM(*["Thinking..."] * 10)
    result = agent.run_agent(fake, box)
    assert result.proposal is None and result.error and result.calls == agent.MAX_CALLS
    assert fake.seen[-1][1] == ["submit_proposal"]  # only submitting is offered on the last step


def test_unknown_tools_and_bad_arguments_are_survivable(box):
    assert "error" in json.loads(box.run("delete_customer", {}))
    assert "error" in json.loads(box.run("get_usage_trend", {"weeks": "many"}))
    assert box.used == []


def test_contacting_a_healthy_customer_is_rejected():
    p = {**GOOD, "cause": "no_problem"}
    assert "do_nothing" in agent.check_proposal(p, ["read_tickets"])


def test_backup_provider_takes_over(box):
    first = FakeLLM([("read_tickets", {})], llm.QuotaExhausted("used up"))
    second = FakeLLM([("read_tickets", {})], [("submit_proposal", GOOD)])
    llms = [first, second]
    assert agent.investigate(llms, box).proposal == GOOD
    assert llms == [second]
    with pytest.raises(llm.QuotaExhausted):
        agent.investigate([FakeLLM(llm.QuotaExhausted("used up"))], box)


def test_tools_hide_the_future(world, tmp_path):
    """The tools must answer the same from a database that stops the day before."""
    as_of = START + timedelta(days=70)
    conn = db.create(tmp_path)
    simulator.initialise(conn, 80, START, seed=5)
    simulator.advance_to(conn, as_of - timedelta(days=1))
    conn.row_factory = sqlite3.Row
    x_then = features.build_features(features.load_tables(conn), as_of)
    x_now = features.build_features(features.load_tables(world), as_of)
    for customer in x_then.index:
        then, now = Toolbox(conn, customer, as_of, x_then), Toolbox(world, customer, as_of, x_now)
        for name in TOOL_NAMES:
            assert then.run(name, {}) == now.run(name, {}), (customer, name)
    conn.close()


def test_older_database_is_upgraded(tmp_path):
    conn = db.create(tmp_path)
    old = db.ACTIONS_SCHEMA.format(actions="main.actions").replace(",'held_out'", "")
    conn.executescript("DROP TABLE investigations; DROP TABLE actions;" + old)
    conn.execute("INSERT INTO actions (customer_id, action_type, reason, proposed_date) VALUES (1,'x','y','2026-01-01')")
    conn.commit(), conn.close()
    conn = db.connect_app(tmp_path)
    conn.execute("UPDATE actions SET status = 'held_out'")
    assert conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM investigations").fetchone()[0] == 0
    conn.close()


@pytest.fixture
def server():
    """A local web server that replays (status, headers, body) and records requests."""
    replies, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, headers, body = replies.pop(0)
            data = json.dumps(body).encode()
            self.send_response(status)
            for k, v in {**headers, "Content-Length": str(len(data))}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield llm.LLM("test", f"http://127.0.0.1:{httpd.server_port}", "m", key="secret-key"), replies, requests
    httpd.shutdown(), httpd.server_close()


OK = {"choices": [{"message": {"role": "assistant", "content": "hi", "reasoning": "hmm",
                               "extra_content": {"google": {"thought_signature": "abc"}}}}],
      "usage": {"prompt_tokens": 7, "total_tokens": 12}}


def test_client_retries_and_keeps_signatures(server):
    client, replies, requests = server
    replies += [(503, {"Retry-After": "0"}, {}), (429, {"Retry-After": "0"}, {}), (200, {}, OK)]
    message, usage = client.complete([{"role": "user", "content": "x"}], [])
    assert message["extra_content"]["google"]["thought_signature"] == "abc" and "reasoning" not in message
    assert usage == {"input": 7, "output": 5} and len(requests) == 3


def test_client_reports_quota_and_never_shows_the_key(server):
    client, replies, _ = server
    replies += [(429, {"Retry-After": "9999"}, {"error": "limit for secret-key"})]
    with pytest.raises(llm.QuotaExhausted) as error:
        client.complete([], [])
    assert "secret-key" not in str(error.value) and "secret-key" not in repr(client)
    replies += [(401, {}, {"error": "bad secret-key"})]
    with pytest.raises(llm.LLMError) as error:
        client.complete([], [])
    assert "secret-key" not in str(error.value)
