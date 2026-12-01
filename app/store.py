"""SQLite storage: document chunks for retrieval, plus policies and claims.

Policyholders are stored only as a pseudonymous reference (holder_ref), never by
name, so the agent can work with claims without handling identity data.
"""
import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id        TEXT PRIMARY KEY,
    doc       TEXT NOT NULL,
    product   TEXT NOT NULL,
    heading   TEXT NOT NULL,
    text      TEXT NOT NULL,
    embedding TEXT
);
CREATE TABLE IF NOT EXISTS policies (
    policy_number TEXT PRIMARY KEY,
    holder_ref    TEXT NOT NULL,
    product       TEXT NOT NULL CHECK (product IN ('MOTOR', 'HOME', 'TRAVEL')),
    start_date    TEXT NOT NULL,
    end_date      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS claims (
    claim_id      TEXT PRIMARY KEY,
    policy_number TEXT NOT NULL REFERENCES policies(policy_number),
    status        TEXT NOT NULL CHECK (status IN ('OPEN', 'IN_REVIEW', 'APPROVED', 'REJECTED', 'PAID')),
    opened_at     TEXT NOT NULL,
    description   TEXT NOT NULL,
    amount_eur    REAL NOT NULL CHECK (amount_eur >= 0)
);
"""

SEED_POLICIES = [
    ("POL-1001", "H-7f3a", "MOTOR", "2026-01-01", "2026-12-31"),
    ("POL-1002", "H-91c2", "HOME", "2026-03-15", "2027-03-14"),
    ("POL-1003", "H-91c2", "TRAVEL", "2026-06-01", "2027-05-31"),
    ("POL-0999", "H-0b55", "MOTOR", "2024-01-01", "2024-12-31"),  # expired
]
SEED_CLAIMS = [
    ("CLM-2001", "POL-1001", "IN_REVIEW", "2026-10-02T09:14:00+00:00", "Rear-end collision in Varese, CAI form signed", 1850.0),
    ("CLM-2002", "POL-1002", "APPROVED", "2026-09-20T16:40:00+00:00", "Burst pipe under kitchen sink", 2300.0),
    ("CLM-2003", "POL-1003", "PAID", "2026-08-11T08:05:00+00:00", "Checked bag lost on flight to Tunis", 640.0),
]


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def seed(conn: sqlite3.Connection) -> None:
    conn.executemany("INSERT OR IGNORE INTO policies VALUES (?, ?, ?, ?, ?)", SEED_POLICIES)
    conn.executemany("INSERT OR IGNORE INTO claims VALUES (?, ?, ?, ?, ?, ?)", SEED_CLAIMS)
    conn.commit()


def replace_chunks(conn: sqlite3.Connection, chunks: list[dict]) -> None:
    conn.execute("DELETE FROM chunks")
    conn.executemany(
        "INSERT INTO chunks (id, doc, product, heading, text, embedding) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (c["id"], c["doc"], c["product"], c["heading"], c["text"],
             json.dumps(c["embedding"]) if c.get("embedding") is not None else None)
            for c in chunks
        ],
    )
    conn.commit()


def load_chunks(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM chunks ORDER BY id").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["embedding"] = json.loads(d["embedding"]) if d["embedding"] else None
        out.append(d)
    return out


def get_claim(conn: sqlite3.Connection, claim_id: str) -> dict | None:
    row = conn.execute(
        """SELECT c.claim_id, c.status, c.opened_at, c.description, c.amount_eur,
                  p.policy_number, p.product
           FROM claims c JOIN policies p USING (policy_number)
           WHERE c.claim_id = ?""",
        (claim_id,),
    ).fetchone()
    return dict(row) if row else None


def get_policy(conn: sqlite3.Connection, policy_number: str) -> dict | None:
    row = conn.execute("SELECT * FROM policies WHERE policy_number = ?", (policy_number,)).fetchone()
    return dict(row) if row else None


def insert_claim(conn: sqlite3.Connection, policy_number: str, description: str, amount_eur: float) -> str:
    n = conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    claim_id = f"CLM-{2001 + n}"
    conn.execute(
        "INSERT INTO claims VALUES (?, ?, 'OPEN', ?, ?, ?)",
        (claim_id, policy_number, datetime.now(timezone.utc).isoformat(timespec="seconds"), description, amount_eur),
    )
    conn.commit()
    return claim_id


def is_active(policy: dict, on: date | None = None) -> bool:
    on = on or date.today()
    return date.fromisoformat(policy["start_date"]) <= on <= date.fromisoformat(policy["end_date"])
