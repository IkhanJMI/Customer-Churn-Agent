"""SQLite storage.

Two files, on purpose:
  app.db    what a real company would have. The model and agent read only this.
  truth.db  the simulator's hidden answers (why a customer is leaving, and how
            they respond to contact). Used only by the simulator and evaluation.
"""
import os
import sqlite3
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data"

APP_SCHEMA = """
CREATE TABLE main.meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE main.customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    company       TEXT NOT NULL,
    email         TEXT NOT NULL,
    plan          TEXT NOT NULL,
    monthly_price REAL NOT NULL,
    channel       TEXT NOT NULL,
    signup_date   TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','churned')),
    churn_date    TEXT
);
CREATE TABLE main.events (
    event_id    INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers,
    ts          TEXT NOT NULL,
    event_name  TEXT NOT NULL,
    platform    TEXT NOT NULL
);
CREATE INDEX main.idx_events_customer ON events (customer_id, ts);
CREATE TABLE main.payments (
    payment_id   INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers,
    payment_date TEXT NOT NULL,
    amount       REAL NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('paid','failed'))
);
CREATE INDEX main.idx_payments_customer ON payments (customer_id, payment_date);
CREATE TABLE main.tickets (
    ticket_id    INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers,
    created_date TEXT NOT NULL,
    body         TEXT NOT NULL,
    resolved_date TEXT
);
CREATE INDEX main.idx_tickets_customer ON tickets (customer_id, created_date);
"""

ACTIONS_SCHEMA = """
CREATE TABLE {actions} (
    action_id     INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers,
    action_type   TEXT NOT NULL,
    reason        TEXT NOT NULL,
    proposed_date TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'proposed'
                  CHECK (status IN ('proposed','approved','rejected','held_out')),
    decided_date  TEXT
);
"""

# Added after the first version, so older databases get these when opened for writing.
RISK_SCHEMA = """
CREATE TABLE IF NOT EXISTS main.risk_scores (
    customer_id INTEGER NOT NULL REFERENCES customers,
    score_date  TEXT NOT NULL,
    risk        REAL NOT NULL,
    risk_rank   INTEGER NOT NULL,
    PRIMARY KEY (customer_id, score_date)
);
"""

AGENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS main.investigations (
    investigation_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers,
    data_date   TEXT NOT NULL,
    model       TEXT NOT NULL,
    risk        REAL,
    cause       TEXT,
    confidence  TEXT,
    summary     TEXT,
    error       TEXT NOT NULL DEFAULT '',
    llm_calls   INTEGER NOT NULL,
    tokens      INTEGER NOT NULL,
    seconds     REAL NOT NULL,
    trace       TEXT NOT NULL,
    action_id   INTEGER REFERENCES actions
);
CREATE TABLE IF NOT EXISTS main.action_outcomes (
    action_id    INTEGER PRIMARY KEY REFERENCES actions,
    checked_date TEXT NOT NULL,
    result       TEXT NOT NULL CHECK (result IN ('stayed','left'))
);
CREATE TABLE IF NOT EXISTS main.runs (
    run_id       INTEGER PRIMARY KEY,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    days_added   INTEGER,
    scored       INTEGER,
    investigated INTEGER,
    outcomes     INTEGER,
    message      TEXT NOT NULL DEFAULT ''
);
"""

TRUTH_SCHEMA = """
CREATE TABLE truth.config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE truth.episodes (
    episode_id    INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL,
    cause         TEXT NOT NULL,
    response_type TEXT NOT NULL,
    onset_date    TEXT NOT NULL,
    end_date      TEXT NOT NULL,
    outcome       TEXT CHECK (outcome IN ('churned','recovered'))
);
CREATE INDEX truth.idx_episodes_customer ON episodes (customer_id, onset_date);
"""


def data_dir(path=None) -> Path:
    return Path(path or os.environ.get("CHURN_DATA_DIR") or DEFAULT_DIR)


def exists(path=None) -> bool:
    return (data_dir(path) / "app.db").exists()


def create(path=None, overwrite=False) -> sqlite3.Connection:
    folder = data_dir(path)
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / "app.db", folder / "truth.db"]
    present = [f for f in files if f.exists()]
    if present and not overwrite:
        raise FileExistsError(f"Database already exists in {folder}")
    for f in present:
        f.unlink()
    for name in ("app.db-journal", "truth.db-journal"):  # left behind if an earlier run was cut off
        (folder / name).unlink(missing_ok=True)
    conn = _open_both(folder)
    # A new database can always be rebuilt, so skip slow disk syncs on this connection.
    # Later connections, such as the nightly job, keep SQLite's safe default.
    conn.execute("PRAGMA main.synchronous = OFF")
    conn.execute("PRAGMA truth.synchronous = OFF")
    conn.executescript(APP_SCHEMA + ACTIONS_SCHEMA.format(actions="main.actions") + RISK_SCHEMA + AGENT_SCHEMA + TRUTH_SCHEMA)
    return conn


def connect_simulator(path=None) -> sqlite3.Connection:
    """Read-write access to both files. For the simulator and evaluation only."""
    folder = data_dir(path)
    for name in ("app.db", "truth.db"):
        if not (folder / name).exists():
            raise FileNotFoundError(f"{folder / name} not found. Run: python -m churn_agent init")
    conn = _open_both(folder)
    _upgrade(conn)
    return conn


def connect_app(path=None) -> sqlite3.Connection:
    """Read-write access to app.db only, for the dashboard."""
    file = data_dir(path) / "app.db"
    if not file.exists():
        raise FileNotFoundError(f"{file} not found. Run: python -m churn_agent init")
    conn = sqlite3.connect(file, timeout=30)
    conn.row_factory = sqlite3.Row
    _upgrade(conn)
    return conn


def _upgrade(conn) -> None:
    conn.executescript(RISK_SCHEMA + AGENT_SCHEMA)
    old = conn.execute("SELECT sql FROM main.sqlite_master WHERE name = 'actions'").fetchone()[0]
    if "held_out" not in old:  # SQLite cannot change a CHECK rule, so copy the table
        conn.executescript("BEGIN;" + ACTIONS_SCHEMA.format(actions="main.actions_new")
                           + "INSERT INTO main.actions_new SELECT * FROM main.actions;"
                             "DROP TABLE main.actions;"
                             "ALTER TABLE main.actions_new RENAME TO actions; COMMIT;")


def connect_readonly(path=None) -> sqlite3.Connection:
    """Read-only access to app.db, without the hidden answers. For the model and agent."""
    uri = (data_dir(path) / "app.db").resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _open_both(folder: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(folder / "app.db", timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("ATTACH DATABASE ? AS truth", (str(folder / "truth.db"),))
    return conn
