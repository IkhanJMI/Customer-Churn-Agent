"""Tests the modelling approach on real data: UCI Online Retail II.

Shoppers have no subscription to cancel, so churn here means "a customer who
bought in the last 180 days buys nothing in the next 90 days".

Data: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D (CC BY 4.0)
"""
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
HORIZON_DAYS = 90
LOOKBACK_DAYS = 180
# Postage, fees, manual adjustments and tests rather than products.
NOT_PRODUCTS = r"^(?:POST|DOT|M|C2|D|S|B|PADS|CRUK|BANK CHARGES|AMAZONFEE|ADJUST.*|TEST.*)$"


def load_orders(folder: Path) -> pd.DataFrame:
    """One row per invoice. Downloads and cleans the data on first use."""
    cache = folder / "retail_orders.csv"
    if not cache.exists():
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / "online_retail_ii.zip"
        if not archive.exists():
            print("Downloading UCI Online Retail II (about 46 MB)...")
            partial = archive.with_suffix(".part")
            with urllib.request.urlopen(URL, timeout=60) as response, open(partial, "wb") as out:
                shutil.copyfileobj(response, out)
            partial.replace(archive)
        print("Reading and cleaning the spreadsheet...")
        with zipfile.ZipFile(archive) as z:
            sheets = pd.read_excel(io.BytesIO(z.read("online_retail_II.xlsx")), sheet_name=None, engine="calamine")
        clean(*sheets.values()).to_csv(cache, index=False)
    return pd.read_csv(cache, parse_dates=["ts"])


def clean(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    first, second = (d.assign(Invoice=d.Invoice.astype(str), StockCode=d.StockCode.astype(str).str.upper())
                     for d in (first, second))
    # Both sheets contain 1-9 December 2010. Keep each invoice once.
    second = second[~second.Invoice.isin(set(first.Invoice))]
    lines = pd.concat([first, second]).drop_duplicates()
    lines = lines[lines["Customer ID"].notna() & (lines.Price > 0)
                  & ~lines.StockCode.str.match(NOT_PRODUCTS)]
    lines = lines.assign(amount=lines.Quantity * lines.Price, customer_id=lines["Customer ID"].astype(int))
    orders = lines.groupby(["customer_id", "Invoice"], as_index=False).agg(
        ts=("InvoiceDate", "min"), amount=("amount", "sum"),
        products=("StockCode", "nunique"), country=("Country", "first"))
    orders["cancelled"] = orders.Invoice.str.startswith("C")
    return orders.sort_values(["ts", "Invoice"]).reset_index(drop=True)


def snapshot(orders: pd.DataFrame, as_of):
    """Features from before `as_of`, and the label from the 90 days starting on it."""
    as_of = pd.Timestamp(as_of)
    past = orders[orders.ts < as_of]
    future = orders[(orders.ts >= as_of) & (orders.ts < as_of + pd.Timedelta(days=HORIZON_DAYS)) & ~orders.cancelled]
    bought = past[~past.cancelled]
    window = bought[bought.ts >= as_of - pd.Timedelta(days=LOOKBACK_DAYS)]
    ids = pd.Index(sorted(window.customer_id.unique()), name="customer_id")

    def total(frame, column=None):
        groups = frame.groupby("customer_id")
        return (groups[column].sum() if column else groups.size()).reindex(ids, fill_value=0)

    def days(n):
        return bought[bought.ts >= as_of - pd.Timedelta(days=n)]

    history = bought[bought.customer_id.isin(ids)].groupby("customer_id").ts
    in_window = window.groupby("customer_id")
    x = pd.DataFrame(index=ids)
    x["days_since_order"] = (as_of - history.max()).dt.total_seconds() / 86400
    x["days_since_first_order"] = (as_of - history.min()).dt.total_seconds() / 86400
    x["orders_30"], x["orders_90"], x["orders_180"] = total(days(30)), total(days(90)), total(window)
    x["orders_all"] = history.size()
    x["spend_90"], x["spend_180"] = total(days(90), "amount"), total(window, "amount")
    x["average_order"] = in_window.amount.mean()
    x["products_per_order"] = in_window.products.mean()
    dated = bought.assign(day=bought.ts.dt.normalize()).drop_duplicates(["customer_id", "day"])
    order_days = total(dated)
    span = (history.max() - history.min()).dt.days
    # Days between orders. One-day customers have none, so use their time as a customer.
    x["usual_gap"] = (span / (order_days - 1)).where(order_days > 1, x.days_since_first_order)
    x["overdue_ratio"] = x.days_since_order / x.usual_gap.clip(lower=1)
    cancelled = past[past.cancelled & (past.ts >= as_of - pd.Timedelta(days=LOOKBACK_DAYS))]
    x["cancellations_180"] = total(cancelled)
    x["is_uk"] = window.groupby("customer_id").country.last() == "United Kingdom"
    y = pd.Series((~ids.isin(future.customer_id.unique())).astype(int), index=ids)
    return x.astype(float), y


def snapshots(orders: pd.DataFrame, step_days=30) -> dict:
    end = orders.ts.max().normalize() + pd.Timedelta(days=1)
    latest = end - pd.Timedelta(days=HORIZON_DAYS)
    earliest = orders.ts.min().normalize() + pd.Timedelta(days=LOOKBACK_DAYS)
    count = (latest - earliest).days // step_days + 1
    return {d: snapshot(orders, d) for d in (latest - pd.Timedelta(days=step_days * i) for i in range(count))}
