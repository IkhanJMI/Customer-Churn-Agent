"""The scheduled job. Safe to run more than once: it only adds missing days.

If the computer was off, the next run catches up. Use --log to write to
logs/nightly.log instead of the screen, as the scheduled task does.
"""
import sys
import traceback
from datetime import datetime
from pathlib import Path


def main() -> int:
    from churn_agent import workflow
    try:
        r = workflow.nightly()
    except FileNotFoundError as error:
        print(error)
        return 1
    except Exception:
        traceback.print_exc(file=sys.stdout)
        return 1
    print(f"Added {r['days_added']} day(s), scored {r['scored']} customers, "
          f"investigated {r['investigated']}, checked {r['outcomes']} outcome(s).")
    if r["message"]:
        print(r["message"])
    return 0


if __name__ == "__main__":
    if "--log" in sys.argv:
        folder = Path(__file__).resolve().parent / "logs"
        folder.mkdir(exist_ok=True)
        with open(folder / "nightly.log", "a", encoding="utf-8") as log:
            sys.stdout = sys.stderr = log
            print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}]", flush=True)
            sys.exit(main())
    sys.exit(main())
