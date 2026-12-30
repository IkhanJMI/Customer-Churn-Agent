from datetime import date, timedelta

import pandas as pd
import pytest

from churn_agent import db, features, modeling, retail, risk, simulator

START = date(2026, 1, 1)


def build(folder, days, customers=120):
    conn = db.create(folder)
    simulator.initialise(conn, customers, START, seed=3)
    simulator.advance_to(conn, START + timedelta(days=days - 1))
    return conn


def test_features_do_not_use_the_future(tmp_path):
    """Features must match those from a database that stops the day before."""
    as_of = START + timedelta(days=70)
    now, later = build(tmp_path / "now", 70), build(tmp_path / "later", 115)
    x_now = features.build_features(features.load_tables(now), as_of)
    tables = features.load_tables(later)
    pd.testing.assert_frame_equal(x_now, features.build_features(tables, as_of))
    pd.testing.assert_frame_equal(x_now, features.build_features(features.load_tables(later, as_of), as_of))
    # The check is only meaningful if the later data really differs.
    assert (tables["tickets"].resolved_date >= pd.Timestamp(as_of)).any()
    assert features.build_labels(tables, as_of, x_now.index).sum() > 0
    now.close(), later.close()


def test_label_window_edges():
    day = pd.Timestamp("2026-03-01")
    customers = pd.DataFrame({"customer_id": [1, 2, 3, 4],
                              "churn_date": [day, day + pd.Timedelta(days=29), day + pd.Timedelta(days=30), pd.NaT]})
    assert list(features.build_labels({"customers": customers}, day, [1, 2, 3, 4])) == [1, 1, 0, 0]


def test_snapshot_dates_have_full_windows():
    dates = features.snapshot_dates("2026-01-01", "2026-12-31")
    assert dates[0] >= pd.Timestamp("2026-01-01") + pd.Timedelta(days=features.LOOKBACK_DAYS)
    assert dates[-1] + pd.Timedelta(days=features.HORIZON_DAYS) == pd.Timestamp("2027-01-01")
    assert features.snapshot_dates("2026-01-01", "2026-02-01") == []


def test_split_leaves_a_gap_between_periods():
    gap = pd.Timedelta(days=30)
    s = modeling.split_dates(pd.date_range("2026-01-01", periods=30, freq="7D"), 30, n_test=4, n_validation=4)
    assert max(s["train"]) + gap <= min(s["test"])
    assert max(s["fit"]) + gap <= min(s["validation"])
    with pytest.raises(ValueError):
        modeling.split_dates(pd.date_range("2026-01-01", periods=5, freq="7D"), 30)


def orders(rows):
    frame = pd.DataFrame(rows, columns=["customer_id", "ts", "amount", "cancelled"])
    return frame.assign(ts=pd.to_datetime(frame.ts), products=1, country="France",
                        Invoice=[str(i) for i in range(len(frame))])


def test_retail_snapshot_ignores_the_future_in_features():
    past = [(1, "2011-01-05", 10.0, False), (1, "2011-02-05", 20.0, False), (2, "2011-02-10", 5.0, False)]
    future = [(1, "2011-03-10", 99.0, False), (2, "2011-03-11", -5.0, True), (3, "2011-03-12", 7.0, False)]
    x_past, _ = retail.snapshot(orders(past), "2011-03-01")
    x_all, y = retail.snapshot(orders(past + future), "2011-03-01")
    pd.testing.assert_frame_equal(x_past, x_all)
    assert y.to_dict() == {1: 0, 2: 1}  # a cancellation does not count as a purchase


def test_retail_cleaning():
    def line(invoice, code="12345", customer=1.0, price=2.0, quantity=3):
        return {"Invoice": invoice, "StockCode": code, "Description": "x", "Quantity": quantity,
                "InvoiceDate": pd.Timestamp("2010-12-05"), "Price": price, "Customer ID": customer, "Country": "France"}
    first = pd.DataFrame([line("A1"), line("A1", "99999"), line("A2", "POST"), line("A3", customer=None)])
    second = pd.DataFrame([line("A1"), line("C5", quantity=-1), line("A6", price=0.0)])
    result = retail.clean(first, second).set_index("Invoice")
    assert set(result.index) == {"A1", "C5"}
    assert result.loc["A1", "amount"] == 12.0  # the repeated invoice is counted once
    assert result.loc["C5", "cancelled"]


def test_train_and_score(tmp_path):
    conn = build(tmp_path, 240, customers=150)
    conn.execute("DROP TABLE main.risk_scores")  # as in a database from step 1
    conn.commit()
    report = risk.train(tmp_path)
    assert report["selected"] in modeling.candidates()
    first, second = risk.score(conn, tmp_path), risk.score(conn, tmp_path)
    pd.testing.assert_frame_equal(first, second)
    active = conn.execute("SELECT COUNT(*) FROM customers WHERE status = 'active'").fetchone()[0]
    assert conn.execute("SELECT COUNT(*) FROM risk_scores").fetchone()[0] == active == len(first)
    assert first.risk.between(0, 1).all()
    conn.close()
