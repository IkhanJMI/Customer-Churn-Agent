"""Command line: python -m churn_agent <command>. Use --help for the list."""
import argparse
import json
import time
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
    agent = commands.add_parser("evaluate-agent", help="measure how often the agent finds the right reason")
    agent.add_argument("--split", choices=["test", "dev"], default="test")
    agent.add_argument("--rules-only", action="store_true", help="skip the LLM methods; needs no key")
    commands.add_parser("demo", help="build a separate demo database with past actions and outcomes")
    plan = commands.add_parser("schedule", help="run the nightly job automatically every day")
    plan.add_argument("--time", default="21:07", help="24-hour time, for example 21:07")
    plan.add_argument("--remove", action="store_true", help="stop the automatic job")
    args = parser.parse_args()

    if args.command == "evaluate-real":
        return evaluate_real()
    if args.command == "evaluate-agent":
        return evaluate_agent(parser, args)
    if args.command == "schedule":
        return schedule_job(parser, args)
    if args.command == "demo":
        from . import demo
        print("Building the demo database (about a minute)...")
        s = demo.build()
        print(f"Contacted customers who stayed: {s['contacted'][0]} of {s['contacted'][1]}")
        print(f"Held-out customers who stayed:  {s['held_out'][0]} of {s['held_out'][1]}")
        return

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


def evaluate_agent(parser, args):
    from . import evaluation, llm
    try:
        llms = [] if args.rules_only else llm.from_env()
    except llm.LLMError as error:
        parser.exit(1, f"{error}\n")
    if not llms and not args.rules_only:
        parser.exit(1, "No API key found in .env. Add one, or use --rules-only.\n")
    report = evaluation.run(args.split, llms[0] if llms else None)
    print(evaluation.format_report(report))
    if args.split == "test" and llms and report["cases"] == report["planned_cases"]:
        out = db.DEFAULT_DIR.parent / "results" / "agent_evaluation.json"
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved to {out.relative_to(db.DEFAULT_DIR.parent)}")


def schedule_job(parser, args):
    from . import schedule
    try:
        time.strptime(args.time, "%H:%M")
        print(schedule.remove() if args.remove else schedule.install(args.time))
    except ValueError:
        parser.error("--time must look like 21:07")
    except RuntimeError as error:
        parser.exit(1, f"Windows Task Scheduler said: {error}\n")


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
