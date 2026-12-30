"""Command line: python -m churn_agent init | status | train | evaluate-real"""
import argparse
import json
from datetime import date, timedelta

from . import db, simulator


def main():
    parser = argparse.ArgumentParser(prog="python -m churn_agent")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="create the databases and simulate past activity")
    init.add_argument("--customers", type=int, default=500)
    init.add_argument("--days", type=int, default=365, help="days of history, ending yesterday")
    init.add_argument("--seed", type=int, default=42)
    init.add_argument("--force", action="store_true", help="delete and replace existing databases")
    commands.add_parser("status", help="summarise the data")
    commands.add_parser("train", help="train the risk model and score current customers")
    commands.add_parser("evaluate-real", help="test the approach on the UCI Online Retail II dataset")
    args = parser.parse_args()

    if args.command == "evaluate-real":
        return evaluate_real()

    if args.command == "init":
        if args.customers < 1 or args.days < 1:
            parser.error("--customers and --days must be at least 1")
        try:
            conn = db.create(overwrite=args.force)
        except FileExistsError as error:
            parser.exit(1, f"{error}. Use --force to replace it.\n")
        yesterday = date.today() - timedelta(days=1)
        simulator.initialise(conn, args.customers, yesterday - timedelta(days=args.days - 1), args.seed)
        print(f"Simulating {args.days} days for {args.customers} customers...")
        simulator.advance_to(conn, yesterday)
        conn.close()
    elif not db.exists():
        parser.exit(1, "No database yet. Run: python -m churn_agent init\n")
    if args.command == "train":
        return train(parser)
    print_status()


def train(parser):
    from . import modeling, risk  # imported here so that init and status start quickly
    try:
        report = risk.train()
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print("Simulated data. These numbers check that the code works; they are not evidence")
    print("of real-world accuracy. For that, run: python -m churn_agent evaluate-real\n")
    print(modeling.format_report(report))
    conn = db.connect_simulator()
    top = risk.score(conn).head(5)
    print("\nHighest risk today:")
    for customer_id, row in top.iterrows():
        company = conn.execute("SELECT company FROM main.customers WHERE customer_id = ?",
                               (int(customer_id),)).fetchone()[0]
        print(f"  {row.risk:>4.0%}  customer {customer_id:<5} {company}")
    conn.close()


def evaluate_real():
    from . import modeling, retail
    orders = retail.load_orders(db.DEFAULT_DIR / "external")
    report = modeling.evaluate(retail.snapshots(orders), retail.HORIZON_DAYS, "days_since_order")
    print("Real data: UCI Online Retail II. Churn = no purchase in the next 90 days.\n")
    print(modeling.format_report(report))
    out = db.DEFAULT_DIR.parent / "results" / "uci_online_retail_ii.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {out.relative_to(db.DEFAULT_DIR.parent)}")


def print_status():
    conn = db.connect_readonly()
    one = lambda sql: conn.execute(sql).fetchone()[0]
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    print(f"Data from {meta['first_date']} to {meta['last_date']}")
    print(f"  Active customers   {one('SELECT COUNT(*) FROM customers WHERE status = ' + repr('active')):>8,}")
    print(f"  Churned customers  {one('SELECT COUNT(*) FROM customers WHERE status = ' + repr('churned')):>8,}")
    for table in ("events", "payments", "tickets", "actions"):
        print(f"  {table.capitalize():<18} {one(f'SELECT COUNT(*) FROM {table}'):>8,}")
    conn.close()


if __name__ == "__main__":
    main()
