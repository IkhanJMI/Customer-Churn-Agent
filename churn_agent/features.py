"""Turns raw app data into one row per customer, as known on a given date.

The rule that prevents leakage: features for `as_of` use only records dated
BEFORE `as_of`. The label looks at `as_of` and later. Nothing crosses that line.
"""
import pandas as pd

HORIZON_DAYS = 30   # predict: will this customer cancel in the next 30 days?
LOOKBACK_DAYS = 56  # the longest usage window below
CORE_ACTIONS = ["create_project", "view_report", "invite_teammate", "use_integration", "export_data"]


def load_tables(conn, as_of=None) -> dict:
    """Loads the raw tables. Pass `as_of` to skip events too old to matter for that date."""
    oldest = str((pd.Timestamp(as_of) - pd.Timedelta(days=LOOKBACK_DAYS)).date()) if as_of else ""
    def read(sql, *date_columns):
        return pd.read_sql_query(sql, conn, parse_dates=list(date_columns))
    return {
        "customers": read("SELECT customer_id, monthly_price, signup_date, churn_date FROM main.customers",
                          "signup_date", "churn_date"),
        "events": read(f"SELECT customer_id, ts, event_name FROM main.events WHERE ts >= '{oldest}'", "ts"),
        "payments": read("SELECT customer_id, payment_date, status FROM main.payments", "payment_date"),
        "tickets": read("SELECT customer_id, created_date, resolved_date FROM main.tickets",
                        "created_date", "resolved_date"),
    }


def build_features(tables: dict, as_of) -> pd.DataFrame:
    """Features for customers who are active on the morning of `as_of`."""
    as_of = pd.Timestamp(as_of)
    c = tables["customers"]
    c = c[(c.signup_date < as_of) & (c.churn_date.isna() | (c.churn_date >= as_of))].set_index("customer_id")

    def since(frame, column, days):
        return frame[(frame[column] < as_of) & (frame[column] >= as_of - pd.Timedelta(days=days))]

    def count(frame):
        return frame.groupby("customer_id").size().reindex(c.index, fill_value=0)

    def active_days(frame):
        return frame.ts.dt.normalize().groupby(frame.customer_id).nunique().reindex(c.index, fill_value=0)

    events = since(tables["events"], "ts", LOOKBACK_DAYS)
    recent = since(events, "ts", 14)
    month = since(events, "ts", 30)
    earlier = events[events.ts < as_of - pd.Timedelta(days=14)]

    x = pd.DataFrame(index=c.index)
    x["tenure_days"] = (as_of - c.signup_date).dt.days
    x["monthly_price"] = c.monthly_price

    last_seen = events.groupby("customer_id").ts.max().reindex(c.index)
    idle = (as_of - last_seen).dt.total_seconds() / 86400
    x["days_since_active"] = idle.fillna(x.tenure_days.clip(upper=LOOKBACK_DAYS))

    # Compare the last 2 weeks with the customer's own earlier habit. New
    # customers have fewer earlier weeks, so use the days they really had.
    x["active_days_14"] = active_days(recent)
    earlier_days = (x.tenure_days - 14).clip(0, LOOKBACK_DAYS - 14)
    usual = (active_days(earlier) / earlier_days.where(earlier_days >= 7) * 14)
    x["usage_vs_usual"] = ((x.active_days_14 + 1) / (usual + 1)).fillna(1.0)

    core = recent[recent.event_name.isin(CORE_ACTIONS)]
    x["core_actions_14"] = count(core)
    month_core = month[month.event_name.isin(CORE_ACTIONS)]
    x["features_used_30"] = (month_core.groupby("customer_id").event_name.nunique()
                             .reindex(c.index, fill_value=0))
    x["errors_14"] = count(recent[recent.event_name == "error_shown"])
    x["exports_14"] = count(recent[recent.event_name == "export_data"])
    x["pricing_views_30"] = count(month[month.event_name == "view_pricing"])
    x["disconnects_30"] = count(month[month.event_name == "disconnect_integration"])

    payments = since(tables["payments"], "payment_date", 35)
    x["failed_payments_35"] = count(payments[payments.status == "failed"])
    latest = payments.sort_values("payment_date", kind="stable").groupby("customer_id").status.last()
    x["last_payment_failed"] = (latest == "failed").reindex(c.index, fill_value=False).astype(int)

    tickets = tables["tickets"]
    x["tickets_30"] = count(since(tickets, "created_date", 30))
    # A ticket resolved on or after `as_of` was still open as far as we could know.
    x["open_tickets"] = count(tickets[(tickets.created_date < as_of)
                                      & (tickets.resolved_date.isna() | (tickets.resolved_date >= as_of))])
    return x.astype(float)


def build_labels(tables: dict, as_of, customer_ids) -> pd.Series:
    as_of = pd.Timestamp(as_of)
    churn = tables["customers"].set_index("customer_id").churn_date.reindex(customer_ids)
    return ((churn >= as_of) & (churn < as_of + pd.Timedelta(days=HORIZON_DAYS))).astype(int)


def snapshot(tables: dict, as_of):
    x = build_features(tables, as_of)
    return x, build_labels(tables, as_of, x.index)


def snapshot_dates(first_date, last_date, step_days=7) -> list:
    """Dates with a full lookback before them and a full outcome window after them."""
    latest = pd.Timestamp(last_date) + pd.Timedelta(days=1 - HORIZON_DAYS)
    earliest = pd.Timestamp(first_date) + pd.Timedelta(days=LOOKBACK_DAYS)
    if latest < earliest:
        return []
    count = (latest - earliest).days // step_days + 1  # counted back from the newest date
    return list(pd.date_range(end=latest, periods=count, freq=f"{step_days}D"))
