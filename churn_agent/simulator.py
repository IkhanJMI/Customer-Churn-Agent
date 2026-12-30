"""Simulates customers of a fictional SaaS product, one day at a time.

How a customer leaves
  1. A healthy customer may start an "episode" with a hidden cause.
  2. For some weeks their behaviour shows noisy signs of that cause.
  3. The episode ends in churn or recovery. That depends on their hidden
     response type and on whether an approved action reached them in time:

     persuadable   recovers only if the action matches the cause
     sure_thing    recovers anyway
     lost_cause    churns anyway
     sleeping_dog  recovers if left alone, churns if contacted

Every random draw is seeded by (seed, customer, day). Running 30 days at once or
one by one gives the same result, and acting on one customer changes only them.
"""
import random
import sqlite3
from datetime import date, datetime, timedelta

from . import content

PLANS = {"Starter": 19.0, "Team": 59.0, "Business": 149.0}
CHANNELS = ["organic", "paid_ads", "referral", "partner"]
FEATURES = ["create_project", "view_report", "invite_teammate", "use_integration", "export_data"]
FEATURE_WEIGHTS = [30, 40, 6, 18, 6]

# Which action addresses which cause.
ACTION_FOR_CAUSE = {
    "poor_onboarding": "onboarding_session",
    "product_issues": "priority_support",
    "payment_failure": "payment_update_reminder",
    "price_sensitivity": "plan_or_discount_offer",
    "competitor_switch": "success_manager_call",
}
ACTION_TYPES = sorted(ACTION_FOR_CAUSE.values()) + ["do_nothing"]

NO_SIGNAL = "no_visible_signal"
ONSET_CAUSES = ["product_issues", "payment_failure", "price_sensitivity", "competitor_switch", NO_SIGNAL]
ONSET_WEIGHTS = [28, 20, 22, 20, 10]
DAILY_ONSET = 0.0015
POOR_ONBOARDING_RATE = 0.20
DAILY_SIGNUPS_PER_CUSTOMER = 0.0015

RESPONSE_TYPES = ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]
RESPONSE_WEIGHTS = [45, 20, 25, 10]

# Share of normal activity left by the end of an episode.
ACTIVITY_FLOOR = {
    "poor_onboarding": 0.10,
    "product_issues": 0.25,
    "payment_failure": 0.75,  # often leaves by accident, so usage stays high
    "price_sensitivity": 0.45,
    "competitor_switch": 0.10,
    NO_SIGNAL: 1.0,
}


def initialise(conn: sqlite3.Connection, customers: int, start: date, seed: int) -> None:
    """Create the starting customers. `start` is the first day to be simulated."""
    conn.execute("INSERT INTO truth.config VALUES ('seed', ?)", (str(seed),))
    conn.execute("INSERT INTO truth.config VALUES ('initial_customers', ?)", (str(customers),))
    conn.execute("INSERT INTO main.meta VALUES ('first_date', ?)", (start.isoformat(),))
    conn.execute("INSERT INTO main.meta VALUES ('last_date', ?)",
                 ((start - timedelta(days=1)).isoformat(),))
    rng = random.Random(f"{seed}:initial")
    for _ in range(customers):
        _add_customer(conn, rng, start - timedelta(days=rng.randint(30, 720)))
    conn.commit()


def last_date(conn: sqlite3.Connection) -> date:
    return date.fromisoformat(conn.execute(
        "SELECT value FROM main.meta WHERE key = 'last_date'").fetchone()[0])


def advance_to(conn: sqlite3.Connection, target: date) -> int:
    """Simulate every missing day up to and including `target`. Returns days added."""
    days = 0
    day = last_date(conn) + timedelta(days=1)
    while day <= target:
        with conn:  # each day is saved completely or not at all
            _simulate_day(conn, day)
        day += timedelta(days=1)
        days += 1
    return days


def _simulate_day(conn, day: date) -> None:
    config = dict(conn.execute("SELECT key, value FROM truth.config").fetchall())
    seed = config["seed"]
    today = day.isoformat()

    rng = random.Random(f"{seed}:{today}:signups")
    for _ in range(int(config["initial_customers"])):
        if rng.random() < DAILY_SIGNUPS_PER_CUSTOMER:
            customer_id = _add_customer(conn, rng, day)
            if rng.random() < POOR_ONBOARDING_RATE:
                _start_episode(conn, rng, customer_id, "poor_onboarding", day)

    open_episodes = {r["customer_id"]: r for r in conn.execute(
        "SELECT * FROM truth.episodes WHERE outcome IS NULL")}
    open_tickets = {}
    for r in conn.execute("SELECT ticket_id, customer_id FROM main.tickets WHERE resolved_date IS NULL"):
        open_tickets.setdefault(r["customer_id"], []).append(r["ticket_id"])

    customers = conn.execute("SELECT * FROM main.customers WHERE status = 'active'").fetchall()
    for customer in customers:
        cid = customer["customer_id"]
        rng = random.Random(f"{seed}:{today}:{cid}")
        episode = open_episodes.get(cid)

        if episode and today >= episode["end_date"]:
            outcome = _resolve(conn, episode)
            conn.execute("UPDATE truth.episodes SET outcome = ? WHERE episode_id = ?",
                         (outcome, episode["episode_id"]))
            if outcome == "churned":
                _churn(conn, rng, cid, day)
                continue
            episode = None
        elif not episode and rng.random() < DAILY_ONSET:
            cause = rng.choices(ONSET_CAUSES, ONSET_WEIGHTS)[0]
            episode = _start_episode(conn, rng, cid, cause, day)

        _activity(conn, rng, seed, customer, day, episode)
        _billing(conn, rng, seed, customer, day, episode)
        _tickets(conn, rng, cid, day, episode, open_tickets.get(cid, []))

    conn.execute("UPDATE main.meta SET value = ? WHERE key = 'last_date'", (today,))


def _add_customer(conn, rng, signup: date) -> int:
    plan = rng.choices(list(PLANS), [50, 35, 15])[0]
    name = f"{rng.choice(content.FIRST)} {rng.choice(content.LAST)}"
    company = f"{rng.choice(content.COMPANY_A)} {rng.choice(content.COMPANY_B)}"
    cur = conn.execute(
        "INSERT INTO main.customers (name, company, email, plan, monthly_price, channel, signup_date)"
        " VALUES (?, ?, '', ?, ?, ?, ?)",
        (name, company, plan, PLANS[plan], rng.choice(CHANNELS), signup.isoformat()))
    email = f"{name.lower().replace(' ', '.')}{cur.lastrowid}@example.com"
    conn.execute("UPDATE main.customers SET email = ? WHERE customer_id = ?", (email, cur.lastrowid))
    return cur.lastrowid


def _start_episode(conn, rng, customer_id, cause, day):
    if cause == NO_SIGNAL:  # leaves suddenly and nothing can stop it
        response, length = "lost_cause", 1
    else:
        response, length = rng.choices(RESPONSE_TYPES, RESPONSE_WEIGHTS)[0], rng.randint(21, 50)
    cur = conn.execute(
        "INSERT INTO truth.episodes (customer_id, cause, response_type, onset_date, end_date)"
        " VALUES (?, ?, ?, ?, ?)",
        (customer_id, cause, response, day.isoformat(), (day + timedelta(days=length)).isoformat()))
    return conn.execute("SELECT * FROM truth.episodes WHERE episode_id = ?", (cur.lastrowid,)).fetchone()


def _resolve(conn, episode) -> str:
    contacts = [r["action_type"] for r in conn.execute(
        "SELECT action_type FROM main.actions WHERE customer_id = ? AND status = 'approved'"
        " AND action_type != 'do_nothing' AND decided_date >= ? AND decided_date < ?",
        (episode["customer_id"], episode["onset_date"], episode["end_date"]))]
    response = episode["response_type"]
    if response == "sure_thing":
        return "recovered"
    if response == "lost_cause":
        return "churned"
    if response == "sleeping_dog":
        return "churned" if contacts else "recovered"
    return "recovered" if ACTION_FOR_CAUSE[episode["cause"]] in contacts else "churned"


def _churn(conn, rng, customer_id, day):
    _event(conn, rng, customer_id, day, "cancel_subscription")
    conn.execute("UPDATE main.customers SET status = 'churned', churn_date = ? WHERE customer_id = ?",
                 (day.isoformat(), customer_id))
    conn.execute("UPDATE main.tickets SET resolved_date = ? WHERE customer_id = ? AND resolved_date IS NULL",
                 (day.isoformat(), customer_id))


def _progress(episode, day) -> float:
    onset, end = date.fromisoformat(episode["onset_date"]), date.fromisoformat(episode["end_date"])
    return min(1.0, (day - onset).days / max(1, (end - onset).days))


def _on_break(seed, customer_id, day) -> bool:
    """Harmless 7-14 day breaks, so that low usage alone does not prove churn risk."""
    block, offset = divmod(day.toordinal(), 90)
    rng = random.Random(f"{seed}:{customer_id}:break:{block}")
    start, length = rng.randint(0, 75), rng.randint(7, 14)
    return rng.random() < 0.25 and start <= offset < start + length


def _activity(conn, rng, seed, customer, day, episode):
    cid = customer["customer_id"]
    habits = random.Random(f"{seed}:{cid}:habits")
    active_chance = habits.uniform(0.35, 0.9)
    actions_per_day = habits.uniform(1.5, 6)

    level = 0.15 if _on_break(seed, cid, day) else 1.0
    cause = episode["cause"] if episode else None
    if episode:
        # Usage falls quickly at first, then levels out.
        level *= 1 - (1 - ACTIVITY_FLOOR[cause]) * min(1.0, 1.5 * _progress(episode, day))
    if day.weekday() >= 5:
        level *= 0.35

    if rng.random() < active_chance * level:
        _event(conn, rng, cid, day, "login")
        weights = [2, 10, 0, 0, 0] if cause == "poor_onboarding" else FEATURE_WEIGHTS
        for _ in range(max(1, round(rng.gauss(actions_per_day * max(level, 0.3), 1)))):
            _event(conn, rng, cid, day, rng.choices(FEATURES, weights)[0])
        if rng.random() < (0.55 if cause == "product_issues" else 0.03):
            for _ in range(rng.randint(1, 3)):
                _event(conn, rng, cid, day, "error_shown")
        if rng.random() < (0.35 if cause == "price_sensitivity" else 0.02):
            _event(conn, rng, cid, day, "view_pricing")
        if cause == "competitor_switch" and rng.random() < 0.40:
            for _ in range(rng.randint(2, 5)):
                _event(conn, rng, cid, day, "export_data")
    if cause == "competitor_switch" and rng.random() < 0.04:
        _event(conn, rng, cid, day, "disconnect_integration")


def _event(conn, rng, customer_id, day, name):
    ts = datetime(day.year, day.month, day.day, rng.randint(7, 21), rng.randint(0, 59), rng.randint(0, 59))
    conn.execute("INSERT INTO main.events (customer_id, ts, event_name, platform) VALUES (?, ?, ?, ?)",
                 (customer_id, ts.isoformat(sep=" "), name, rng.choices(["web", "mobile"], [75, 25])[0]))


def _billing(conn, rng, seed, customer, day, episode):
    def record(status):
        conn.execute("INSERT INTO main.payments (customer_id, payment_date, amount, status) VALUES (?, ?, ?, ?)",
                     (customer["customer_id"], day.isoformat(), customer["monthly_price"], status))

    # Capped at 26 so that a retry two days later stays in the same month.
    billing_day = min(date.fromisoformat(customer["signup_date"]).day, 26)
    failing = episode is not None and episode["cause"] == "payment_failure"
    if failing:
        since_onset = (day - date.fromisoformat(episode["onset_date"])).days
        if since_onset in (0, 3, 7, 14) or day.day == billing_day:
            record("failed")
        return
    # Ordinary one-off failures succeed on a retry two days later.
    one_off = random.Random(f"{seed}:{customer['customer_id']}:bill:{day:%Y-%m}").random() < 0.04
    if day.day == billing_day:
        record("failed" if one_off else "paid")
    elif one_off and day.day == billing_day + 2:
        record("paid")


def _tickets(conn, rng, customer_id, day, episode, open_ids):
    cause = episode["cause"] if episode else None
    fix_chance = 0.05 if cause == "product_issues" else 0.40
    for ticket_id in open_ids:
        if rng.random() < fix_chance:
            conn.execute("UPDATE main.tickets SET resolved_date = ? WHERE ticket_id = ?",
                         (day.isoformat(), ticket_id))
    body = None
    if cause in content.CAUSE_TICKETS and rng.random() < 0.04:
        body = rng.choice(content.CAUSE_TICKETS[cause])
    elif rng.random() < 0.004:
        body = rng.choice(content.GENERAL_TICKETS)
    if body:
        conn.execute("INSERT INTO main.tickets (customer_id, created_date, body) VALUES (?, ?, ?)",
                     (customer_id, day.isoformat(), body))
