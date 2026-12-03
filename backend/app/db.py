"""SQLite storage for check history and perceptual-hash lookup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "photofraud.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    filename TEXT NOT NULL,
    ai_share INTEGER NOT NULL,
    confidence REAL NOT NULL,
    verdict TEXT NOT NULL,
    policy TEXT NOT NULL,
    phash TEXT NOT NULL,
    dhash TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def find_closest(phash: str, dhash: str) -> dict | None:
    """Return the nearest stored hash and both Hamming distances."""
    with connect() as conn:
        rows = conn.execute("SELECT id, filename, created_at, phash, dhash FROM checks").fetchall()
    if not rows:
        return None

    best: dict | None = None
    for row in rows:
        p_dist = _hamming(phash, row["phash"])
        d_dist = _hamming(dhash, row["dhash"])
        distance = min(p_dist, d_dist)
        method = "pHash" if p_dist <= d_dist else "dHash"
        if best is None or distance < best["distance"]:
            best = {
                "id": row["id"],
                "filename": row["filename"],
                "created_at": row["created_at"],
                "distance": distance,
                "method": method,
            }
    return best


def insert_check(
    *,
    filename: str,
    ai_share: int,
    confidence: float,
    verdict: str,
    policy: str,
    phash: str,
    dhash: str,
) -> int:
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO checks (filename, ai_share, confidence, verdict, policy, phash, dhash)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (filename, ai_share, confidence, verdict, policy, phash, dhash),
        )
        return int(cur.lastrowid)


def list_checks(limit: int = 8) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, filename, ai_share, confidence, verdict, policy
            FROM checks
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def _hamming(left: str, right: str) -> int:
    if len(left) != len(right) or not left:
        return 64
    return (int(left, 16) ^ int(right, 16)).bit_count()
