"""The dashboard. Start it with: python -m streamlit run app.py"""
import json
import re
from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from churn_agent import db, workflow

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
TOOL_LABELS = {
    "get_customer_profile": "Looked at the customer profile", "get_usage_trend": "Checked weekly usage",
    "get_payments": "Checked payments", "read_tickets": "Read support tickets",
    "compare_with_peers": "Compared with other customers", "check_past_actions": "Checked past actions",
}
STATUS_LABELS = {"proposed": "Waiting for you", "approved": "Approved", "rejected": "Rejected",
                 "held_out": "Held out"}

st.set_page_config(page_title="Customer Churn Agent", page_icon=":material/monitoring:", layout="wide")


def words(name) -> str:
    return str(name).replace("_", " ").capitalize() if name else "Not known"


def plain(text) -> str:
    """Escapes Markdown, because tickets and LLM replies are untrusted text."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$<>~:&])", r"\\\1", str(text))


def show_rows(rows, empty, **options):
    if len(rows):
        st.dataframe(rows, hide_index=True, **options)
    else:
        st.caption(empty)


def table(conn, sql, *params) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def open_database():
    choices = {}
    if db.exists():
        choices["My data"] = db.data_dir()
    if db.exists(db.data_dir() / "demo"):
        choices["Demo data"] = db.data_dir() / "demo"
    if not choices:
        st.title("Customer Churn Agent")
        st.info("There is no data yet. Run one of these in a terminal, then refresh this page.")
        st.code("python -m churn_agent demo", language="bash")
        st.code("python -m churn_agent init\npython -m churn_agent train\npython run_nightly.py", language="bash")
        st.stop()
    names = list(choices)
    asked = "Demo data" if st.query_params.get("data") == "demo" else names[0]
    name = st.sidebar.radio("Data", names, index=names.index(asked) if asked in names else 0)
    conn = db.connect_app(choices[name])
    last = conn.execute("SELECT value FROM meta WHERE key = 'last_date'").fetchone()[0]
    st.sidebar.caption(f"All customers are simulated. Data runs to {last}.")
    if name == "Demo data":
        st.sidebar.caption("In the demo, fixed rules did the investigating, and past proposals were "
                           "approved automatically.")
    return choices[name], conn, last


def overview():
    st.title("Customers at risk")
    active = conn.execute("SELECT COUNT(*) FROM customers WHERE status = 'active'").fetchone()[0]
    waiting = conn.execute("SELECT COUNT(*) FROM actions WHERE status = 'proposed'").fetchone()[0]
    risks = table(conn, """
        SELECT s.risk_rank, c.customer_id, c.company, c.plan, c.monthly_price, s.risk, i.cause, a.action_type, a.status
        FROM risk_scores s JOIN customers c USING (customer_id)
        LEFT JOIN investigations i ON i.investigation_id = (
            SELECT MAX(investigation_id) FROM investigations WHERE customer_id = c.customer_id AND error = '')
        LEFT JOIN actions a ON a.action_id = i.action_id
        WHERE s.score_date = (SELECT MAX(score_date) FROM risk_scores) AND c.status = 'active'
        ORDER BY s.risk_rank""")
    if risks.empty:
        st.info("No risk scores yet. Run `python -m churn_agent train` in a terminal.")
        return
    high = risks[risks.risk >= 0.30]
    a, b, c, d = st.columns(4)
    a.metric("Active customers", f"{active:,}")
    b.metric("At 30% risk or more", len(high))
    c.metric("Their monthly revenue", f"${high.monthly_price.sum():,.0f}")
    d.metric("Waiting for your decision", waiting)

    view = risks.head(25).assign(
        risk=risks.risk * 100, cause=risks.cause.map(lambda x: words(x) if isinstance(x, str) else "Not investigated"),
        action_type=risks.action_type.map(lambda x: words(x) if isinstance(x, str) else "—"),
        status=risks.status.map(lambda x: STATUS_LABELS.get(x, "—")))
    st.subheader("Riskiest 25 customers")
    st.dataframe(view[["risk_rank", "customer_id", "company", "plan", "risk", "cause", "action_type", "status"]],
                 hide_index=True, height=560, column_config={
        "risk_rank": st.column_config.NumberColumn("Rank", width="small"),
        "customer_id": st.column_config.NumberColumn("ID", width="small", format="%d"),
        "company": "Company", "plan": "Plan",
        "risk": st.column_config.ProgressColumn("Risk, next 30 days", min_value=0, max_value=100, format="%.0f%%"),
        "cause": "Likely reason", "action_type": "Proposed action", "status": "Status"})
    st.caption("Use the risk scores to rank customers. They are estimates, not exact probabilities.")


def usage_chart(customer_id):
    end = date.fromisoformat(last) + timedelta(days=1)
    events = table(conn, "SELECT DISTINCT date(ts) AS day FROM events WHERE customer_id = ? AND ts >= ?",
                   customer_id, (end - timedelta(weeks=12)).isoformat())
    days = pd.to_datetime(events.day)
    weeks = [pd.Timestamp(end - timedelta(weeks=i)) for i in range(12, 0, -1)]
    data = pd.DataFrame({"week": weeks, "days": [
        int(((days >= w) & (days < w + pd.Timedelta(weeks=1))).sum()) for w in weeks]})
    data["label"] = data.week.dt.strftime("%d %b")
    chart = alt.Chart(data).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
        x=alt.X("label:N", sort=None, title="Week starting", scale=alt.Scale(paddingInner=0.35), axis=alt.Axis(labelAngle=0, ticks=False)),
        y=alt.Y("days:Q", title="Active days", scale=alt.Scale(domain=[0, 7]), axis=alt.Axis(tickCount=4)),
        tooltip=[alt.Tooltip("label:N", title="Week starting"), alt.Tooltip("days:Q", title="Active days")],
    ).properties(height=220)
    st.altair_chart(style(chart))


def style(chart):
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor="#c2c2c2",
                            tickColor="#c2c2c2", titleFontWeight="normal")
            .configure_axisX(grid=False))


def show_trace(trace):
    step = 0
    for item in trace:
        if item["type"] == "tool":
            step += 1
            with st.expander(f"{step}. {TOOL_LABELS.get(item['name'], item['name'])}"):
                show_result(item["name"], item["result"])
        elif item["type"] == "note":
            st.markdown("**Agent's note:** " + plain(item["text"]))
        elif item["type"] == "rejected":
            st.markdown("**Sent back for correction:** " + plain(item["problem"]))


def show_result(name, result):
    if "error" in result:
        st.markdown(plain(result["error"]))
    elif name == "get_customer_profile":
        st.dataframe(pd.DataFrame({"Detail": [words(k) for k in result], "Value": [str(v) for v in result.values()]}),
                     hide_index=True)
    elif name == "get_usage_trend":
        rows = [{"Week starting": w["week_starting"], "Active days": w["active_days"],
                 **{words(k): v for k, v in w["events"].items()}} for w in result["weeks"]]
        st.dataframe(pd.DataFrame(rows).fillna(0), hide_index=True)
    elif name == "check_past_actions":
        for title, rows in (("This customer", result["this_customer"]),
                            ("All customers, 30 days after the decision",
                             result["results_so_far_30_days_after_decision"])):
            st.markdown(f"**{title}**")
            show_rows(pd.DataFrame(rows).rename(columns=words), "Nothing yet.")
    else:
        rows = result.get("signals") or result.get("payments") or result.get("tickets")
        show_rows(pd.DataFrame(rows).rename(columns=words), "None found.")


def show_investigation(i):
    p = next((t for t in json.loads(i["trace"]) if t["type"] == "proposal"), None)
    if p is None:
        st.warning("This investigation did not finish. " + plain(i["error"]))
    else:
        a, b, c = st.columns(3)
        a.markdown(f"**Likely reason**  \n{words(p['cause'])}")
        b.markdown(f"**Proposed action**  \n{words(p['action'])}")
        c.markdown(f"**Confidence**  \n{words(p['confidence'])}")
        st.markdown(plain(p["summary"]))
        st.markdown("**Evidence**")
        for e in p["evidence"]:
            st.markdown(f"- {plain(e['finding'])} *({words(e['tool'])})*")


def customer():
    st.title("Customer detail")
    people = table(conn, """
        SELECT c.customer_id, c.company, c.plan, c.monthly_price, c.signup_date, s.risk FROM customers c
        JOIN risk_scores s USING (customer_id)
        WHERE s.score_date = (SELECT MAX(score_date) FROM risk_scores) AND c.status = 'active' ORDER BY s.risk_rank""")
    if people.empty:
        st.info("No risk scores yet. Run `python -m churn_agent train` in a terminal.")
        return
    people = people.set_index("customer_id")
    asked = st.query_params.get("customer", "")
    ids = list(people.index)
    cid = st.selectbox("Customer, riskiest first", ids,
                       index=ids.index(int(asked)) if asked.isdigit() and int(asked) in ids else 0,
                       format_func=lambda i: f"{people.company[i]} (ID {i}), {people.risk[i]:.0%} risk")
    c = people.loc[cid]
    st.caption(f"{c.plan} plan, \\${c.monthly_price:.0f} a month, customer since {c.signup_date}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Why they may leave")
        rows = conn.execute("SELECT * FROM investigations WHERE customer_id = ? ORDER BY investigation_id DESC",
                            (cid,)).fetchall()
        if not rows:
            st.info("Not investigated yet. The nightly job starts with the riskiest customers.")
        else:
            i = rows[0]
            show_investigation(i)
            st.markdown("**Steps it took**")
            show_trace(json.loads(i["trace"]))
            st.caption(f"Investigated {i['data_date']} by {i['model']}, {i['llm_calls']} LLM calls, "
                       f"{i['tokens']:,} tokens, {i['seconds']:.0f} seconds")
    with right:
        st.subheader("Active days per week")
        usage_chart(cid)
        st.subheader("Recent tickets")
        tickets = conn.execute("SELECT created_date, body, resolved_date FROM tickets WHERE customer_id = ?"
                               " ORDER BY created_date DESC LIMIT 5", (cid,)).fetchall()
        for t in tickets:
            st.markdown(plain(t["body"]))
            st.caption(f"{t['created_date']}, {'resolved' if t['resolved_date'] else 'open'}")
        if not tickets:
            st.caption("No tickets.")
        st.subheader("Recent payments")
        payments = table(conn, "SELECT payment_date AS Date, amount AS Amount, status AS Status FROM payments"
                               " WHERE customer_id = ? ORDER BY payment_date DESC, payment_id DESC LIMIT 6", cid)
        st.dataframe(payments.assign(Status=payments.Status.map(words)), hide_index=True, column_config={
            "Amount": st.column_config.NumberColumn(format="$%.0f")})


def make_decision(folder, action_id, company, approve):
    # Button handlers run before the page does, so this needs its own connection.
    own = db.connect_app(folder)
    try:
        status = workflow.decide(own, action_id, approve)
    except ValueError as error:
        st.session_state.notice = str(error)
        return
    finally:
        own.close()
    st.session_state.notice = {
        "approved": f"Approved for {company}. The result is checked in {workflow.OUTCOME_DAYS} days.",
        "rejected": f"Rejected for {company}.",
        "held_out": f"Approved, but {company} was picked for the comparison group and will not be contacted.",
    }[status]


def approvals():
    st.title("Proposals waiting for you")
    st.caption("Approving records your decision in the simulation. No real message is ever sent. One in five approved "
               "actions is held out at random, to compare customers who were and were not contacted.")
    if notice := st.session_state.pop("notice", None):
        st.success(plain(notice))
    rows = conn.execute("""
        SELECT a.action_id, c.company, c.customer_id, c.plan, c.monthly_price, i.* FROM actions a
        JOIN customers c USING (customer_id) JOIN investigations i ON i.action_id = a.action_id
        WHERE a.status = 'proposed' ORDER BY i.risk DESC""").fetchall()
    if not rows:
        st.info("Nothing is waiting. The nightly job adds new proposals.")
    for r in rows:
        with st.container(border=True):
            title, yes, no = st.columns([6, 1, 1], vertical_alignment="center")
            title.markdown(f"#### {r['company']}")
            title.caption(f"ID {r['customer_id']}, {r['plan']} plan, \\${r['monthly_price']:.0f} a month, "
                          f"{r['risk']:.0%} risk")
            yes.button("Approve", key=f"yes{r['action_id']}", type="primary", width="stretch",
                       on_click=make_decision, args=(folder, r["action_id"], r["company"], True))
            no.button("Reject", key=f"no{r['action_id']}", width="stretch",
                      on_click=make_decision, args=(folder, r["action_id"], r["company"], False))
            show_investigation(r)


def results():
    st.title("How well it works")
    saved = db.DEFAULT_DIR.parent / "results"

    st.subheader("Does it find the right reason?")
    file = saved / "agent_evaluation.json"
    if file.exists():
        from churn_agent.evaluation import METHODS
        r = json.loads(file.read_text(encoding="utf-8"))
        data = pd.DataFrame([{
            "Method": METHODS[m], "right": x["accuracy"] * 100, "low": x["accuracy_95ci"][0] * 100,
            "high": x["accuracy_95ci"][1] * 100, "label": f"{x['right_reason']} of {r['cases']}",
            "calls": x["mean_llm_calls"], "tokens": x["mean_tokens"]} for m, x in r["methods"].items()])
        base = alt.Chart(data).encode(y=alt.Y("Method:N", sort=None, title=None,
                                              axis=alt.Axis(labelColor=INK, labelFontSize=13, labelLimit=200, ticks=False, domain=False)))
        tips = [alt.Tooltip("Method:N"), alt.Tooltip("label:N", title="Right reason"),
                alt.Tooltip("low:Q", title="95% interval from", format=".0f"),
                alt.Tooltip("high:Q", title="95% interval to", format=".0f")]
        axis = alt.X("low:Q", title="Right reason found, % (dot) with 95% interval (line)",
                     scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(tickCount=5))
        lines = base.mark_rule(color=BLUE, strokeWidth=2).encode(x=axis, x2="high:Q", tooltip=tips)
        dots = base.mark_circle(color=BLUE, size=130, opacity=1).encode(x="right:Q", tooltip=tips)
        labels = base.mark_text(dy=-15, color=INK).encode(x="right:Q", text="label:N")
        st.altair_chart(style((lines + dots + labels).properties(height=190)))
        st.dataframe(pd.DataFrame([{
            "Method": METHODS[m], "Right reason": f"{x['right_reason']} of {r['cases']}",
            "Right action": f"{x['right_action']} of {r['cases']}",
            "Healthy customers contacted by mistake": "{} of {}".format(*x["healthy_customers_contacted"]),
            "LLM calls each": x["mean_llm_calls"], "Tokens each": x["mean_tokens"]}
            for m, x in r["methods"].items()]), hide_index=True)
        st.caption(f"{r['cases']} simulated customers with known answers, using {r['model']}. The fixed rules were "
                   "written by the author of the simulator, which gives them an advantage. Simulated tickets are "
                   "clearer than real ones, so expect lower scores on real customers.")
    else:
        st.info("Not measured yet. Run `python -m churn_agent evaluate-agent` in a terminal.")

    st.subheader("Did the actions work?")
    s = workflow.outcome_summary(conn)
    a, b = st.columns(2)
    for column, title, (stayed, total) in ((a, "Contacted customers who stayed", s["contacted"]),
                                           (b, "Held-out customers who stayed", s["held_out"])):
        column.metric(title, f"{stayed / total:.0%}" if total else "No results yet")
        column.caption(f"{stayed} of {total} customers, 30 days after the decision")
    if s["contacted"][1] + s["held_out"][1] and min(s["contacted"][1], s["held_out"][1]) < 100:
        st.caption("These groups are too small to prove a difference. Treat this as an early sign only.")

    file = saved / "uci_online_retail_ii.json"
    if file.exists():
        r = json.loads(file.read_text(encoding="utf-8"))
        st.subheader("Does the risk model work on real data?")
        names = {"rule": "Rule: longest since last order", "logistic_regression": "Logistic regression",
                 "gradient_boosting": "Gradient boosting"}
        st.dataframe(pd.DataFrame([{
            "Method": names[k] + (" (chosen)" if k == r["selected"] else ""), "AUC": f"{m['roc_auc']:.3f}",
            "95% interval": "{:.3f} to {:.3f}".format(*m["roc_auc_95ci"]),
            "Churned among riskiest 10%": f"{m['precision_top_10pct']:.1%}"} for k, m in r["test"].items()]),
            hide_index=True)
        st.caption(f"UCI Online Retail II, {r['test_rows']:,} customers. Churn means no purchase in the next 90 days.")


def runs():
    st.title("Nightly runs")
    data = table(conn, "SELECT started_at, finished_at, days_added, scored, investigated, outcomes, message"
                       " FROM runs ORDER BY run_id DESC LIMIT 60")
    if data.empty:
        st.info("The nightly job has not run on this data. Start it with `python run_nightly.py`.")
        return
    st.dataframe(data, hide_index=True, column_config={
        "started_at": "Started", "finished_at": "Finished", "days_added": "Days added", "scored": "Customers scored",
        "investigated": "Investigated", "outcomes": "Outcomes checked",
        "message": st.column_config.TextColumn("Message", width="large")})


page = st.navigation([
    st.Page(overview, title="Customers at risk", icon=":material/list:", default=True),
    st.Page(customer, title="Customer detail", icon=":material/person_search:", url_path="customer"),
    st.Page(approvals, title="Approvals", icon=":material/check_circle:", url_path="approvals"),
    st.Page(results, title="Results", icon=":material/bar_chart:", url_path="results"),
    st.Page(runs, title="Nightly runs", icon=":material/schedule:", url_path="runs"),
])
folder, conn, last = open_database()
try:
    page.run()
finally:
    conn.close()
