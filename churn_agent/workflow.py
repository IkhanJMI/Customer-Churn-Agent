"""What happens around the agent: choosing customers, decisions and outcomes."""
import json
import random
from datetime import date, datetime, timedelta

from . import db, features, simulator
from .agent import investigate, run_rules
from .llm import LLMError
from .tools import Toolbox

PER_NIGHT = 5
MIN_RISK = 0.10           # do not investigate customers the model thinks are fine
REST_DAYS = 21            # do not look at the same customer again too soon
OUTCOME_DAYS = 30         # when to check whether an action worked
HOLD_OUT_SHARE = 0.20     # approved actions that are deliberately not carried out


def choose_customers(conn, limit=PER_NIGHT) -> list:
    """The riskiest customers who are not already waiting for a decision or seen recently."""
    today = simulator.last_date(conn)
    return [(r["customer_id"], r["risk"]) for r in conn.execute(
        """SELECT s.customer_id, s.risk FROM main.risk_scores s JOIN main.customers c USING (customer_id)
           WHERE s.score_date = ? AND s.risk >= ? AND c.status = 'active'
             AND NOT EXISTS (SELECT 1 FROM main.actions a
                             WHERE a.customer_id = s.customer_id AND a.status = 'proposed')
             AND NOT EXISTS (SELECT 1 FROM main.investigations i WHERE i.customer_id = s.customer_id
                             AND i.error = '' AND i.data_date > ?)
           ORDER BY s.risk_rank LIMIT ?""",
        (today.isoformat(), MIN_RISK, (today - timedelta(days=REST_DAYS)).isoformat(), limit))]


def investigate_customers(conn, llms: list, path=None, limit=PER_NIGHT) -> tuple[int, str]:
    """Investigates and saves one customer at a time. Uses fixed rules if `llms` is empty.

    Returns how many were finished, and why it stopped early if it did. Customers
    that were not reached are still at the top of the list on the next run.
    """
    chosen = choose_customers(conn, limit)
    if not chosen:
        return 0, ""
    today = simulator.last_date(conn)
    as_of = today + timedelta(days=1)
    use_rules = not llms
    reader = db.connect_readonly(path)  # the agent never gets a writable connection
    done = 0
    try:
        table = features.build_features(features.load_tables(reader, as_of), as_of)
        for customer_id, risk in chosen:
            box = Toolbox(reader, customer_id, as_of, table)
            result = run_rules(box) if use_rules else investigate(llms, box)
            _save(conn, customer_id, risk, today, result)
            done += 1
    except LLMError as error:
        return done, str(error)
    finally:
        reader.close()
    return done, ""


def _save(conn, customer_id, risk, today, result):
    p = result.proposal or {}
    with conn:
        action_id = None
        if p:
            action_id = conn.execute(
                "INSERT INTO main.actions (customer_id, action_type, reason, proposed_date) VALUES (?, ?, ?, ?)",
                (customer_id, p["action"], p["summary"], today.isoformat())).lastrowid
        conn.execute(
            "INSERT INTO main.investigations (customer_id, data_date, model, risk, cause, confidence, summary,"
            " error, llm_calls, tokens, seconds, trace, action_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (customer_id, today.isoformat(), result.model, risk, p.get("cause"), p.get("confidence"),
             p.get("summary"), result.error, result.calls, result.tokens_in + result.tokens_out,
             result.seconds, json.dumps(result.trace), action_id))


def decide(conn, action_id: int, approve: bool) -> str:
    """Records a person's decision and returns the new status.

    One in five approved actions is held out: the customer is not contacted. Without
    that comparison group, nobody could tell if an action helped or if the customer
    would have stayed anyway.
    """
    action = conn.execute("SELECT action_type FROM actions WHERE action_id = ? AND status = 'proposed'",
                          (action_id,)).fetchone()
    if action is None:
        raise ValueError("This proposal has already been decided.")
    status = "rejected"
    if approve:
        held = (action["action_type"] != "do_nothing"
                and random.Random(f"hold-out:{action_id}").random() < HOLD_OUT_SHARE)
        status = "held_out" if held else "approved"
    with conn:
        changed = conn.execute(
            "UPDATE actions SET status = ?, decided_date = ? WHERE action_id = ? AND status = 'proposed'",
            (status, simulator.last_date(conn).isoformat(), action_id)).rowcount
    if not changed:
        raise ValueError("This proposal has already been decided.")
    return status


def check_outcomes(conn) -> int:
    """30 days after each decision, records whether the customer stayed. Returns how many.

    Customers who leave early are also recorded only on day 30. Recording them
    sooner would make recent actions look worse than they are.
    """
    today = simulator.last_date(conn)
    due = conn.execute(
        """SELECT a.action_id, a.decided_date, c.churn_date FROM main.actions a
           JOIN main.customers c USING (customer_id)
           LEFT JOIN main.action_outcomes o USING (action_id)
           WHERE a.status IN ('approved', 'held_out') AND o.action_id IS NULL AND a.decided_date <= ?""",
        ((today - timedelta(days=OUTCOME_DAYS)).isoformat(),)).fetchall()
    with conn:
        for r in due:
            checked = (date.fromisoformat(r["decided_date"]) + timedelta(days=OUTCOME_DAYS)).isoformat()
            left = r["churn_date"] is not None and r["churn_date"] <= checked
            conn.execute("INSERT INTO main.action_outcomes VALUES (?, ?, ?)",
                         (r["action_id"], checked, "left" if left else "stayed"))
    return len(due)


def outcome_summary(conn) -> dict:
    """Customers who stayed, for contacted and held-out customers. Ignores 'do nothing'."""
    result = {"contacted": [0, 0], "held_out": [0, 0]}
    for r in conn.execute(
            "SELECT a.status, SUM(o.result = 'stayed') AS stayed, COUNT(*) AS total FROM actions a"
            " JOIN action_outcomes o USING (action_id) WHERE a.action_type != 'do_nothing' GROUP BY a.status"):
        result["contacted" if r["status"] == "approved" else "held_out"] = [r["stayed"], r["total"]]
    return result


def nightly(path=None, until: date | None = None, llms: list | None = None) -> dict:
    """The full nightly job. Safe to run more than once a day."""
    from . import llm, risk
    conn = db.connect_simulator(path)
    now = lambda: datetime.now().isoformat(timespec="seconds")
    with conn:
        run_id = conn.execute("INSERT INTO main.runs (started_at) VALUES (?)", (now(),)).lastrowid
    report = {"days_added": 0, "scored": 0, "investigated": 0, "outcomes": 0, "message": ""}
    try:
        report["days_added"] = simulator.advance_to(conn, until or date.today())
        report["outcomes"] = check_outcomes(conn)
        if not risk.model_path(path).exists():
            report["message"] = "No risk model yet. Run: python -m churn_agent train"
        else:
            report["scored"] = len(risk.score(conn, path))
            if llms is None:
                llms = llm.from_env()
            if not llms:
                report["message"] = "No API key found, so fixed rules were used instead of the agent."
            report["investigated"], problem = investigate_customers(conn, llms, path)
            if problem:
                report["message"] = f"Stopped early and will continue next time. {problem}"
    except Exception as error:
        report["message"] = f"Failed: {error}"
        raise
    finally:
        with conn:
            conn.execute(
                "UPDATE main.runs SET finished_at = ?, days_added = ?, scored = ?, investigated = ?, outcomes = ?,"
                " message = ? WHERE run_id = ?",
                (now(), report["days_added"], report["scored"], report["investigated"], report["outcomes"],
                 report["message"], run_id))
        conn.close()
    return report
