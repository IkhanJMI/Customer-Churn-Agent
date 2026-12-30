"""The scheduled job. Safe to run more than once: it only adds missing days.

If the laptop was off, the next run catches up on every missed day.
"""
import sys
from datetime import date

from churn_agent import db, risk, simulator


def main() -> int:
    try:
        conn = db.connect_simulator()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    added = simulator.advance_to(conn, date.today())
    print(f"Added {added} day(s). Data now runs to {simulator.last_date(conn)}.")
    if risk.model_path().exists():
        scores = risk.score(conn)
        print(f"Scored {len(scores)} active customers. Highest risk: {scores.risk.iloc[0]:.0%}.")
    else:
        print("No risk model yet, so nothing was scored. Run: python -m churn_agent train")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
