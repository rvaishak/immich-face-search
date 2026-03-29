import os
import sqlite3
import time

import numpy as np

DB_PATH = os.environ.get("FACE_DB_PATH", "/app/data/faces.db")
UPLOADS_DIR = os.path.join(os.path.dirname(DB_PATH), "uploads")

_ENCODING_VERSION = "ml_service_512_f32"


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS people (
                person_id TEXT PRIMARY KEY,
                name      TEXT,
                encoding  BLOB NOT NULL,
                synced_at REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS uploads (
                id          TEXT PRIMARY KEY,
                encoding    TEXT,
                person_id   TEXT,
                person_name TEXT,
                distance    REAL,
                asset_count INTEGER,
                uploaded_at REAL NOT NULL
            )
        """)
        # Auto-migrate if encoding format changed
        row = conn.execute("SELECT value FROM meta WHERE key='encoding_version'").fetchone()
        if row is None or row[0] != _ENCODING_VERSION:
            conn.execute("DELETE FROM people")
            conn.execute("DELETE FROM meta WHERE key='people_count'")
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('encoding_version', ?)",
                (_ENCODING_VERSION,),
            )
            print(f"Encoding format updated to {_ENCODING_VERSION}, cleared face DB for resync.")


# ── People ─────────────────────────────────────────────────────────────────────

def get_all_people() -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT person_id, name, encoding FROM people").fetchall()
    return [
        {
            "person_id": r["person_id"],
            "name": r["name"],
            "encoding": np.frombuffer(r["encoding"], dtype=np.float32),
        }
        for r in rows
    ]


def get_stored_ids() -> set[str]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT person_id FROM people").fetchall()
    return {r[0] for r in rows}


def upsert_person(person_id: str, name: str | None, encoding: np.ndarray):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO people(person_id, name, encoding, synced_at) VALUES (?,?,?,?)",
            (person_id, name, encoding.astype(np.float32).tobytes(), time.time()),
        )


def update_name(person_id: str, name: str | None):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE people SET name=? WHERE person_id=?", (name, person_id))


def delete_people(person_ids: list[str]):
    if not person_ids:
        return
    placeholders = ",".join("?" * len(person_ids))
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(f"DELETE FROM people WHERE person_id IN ({placeholders})", person_ids)


def count_people() -> int:
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]


# ── Uploads ────────────────────────────────────────────────────────────────────

def create_upload(upload_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO uploads(id, uploaded_at) VALUES (?,?)",
            (upload_id, time.time()),
        )


def update_upload(upload_id: str, encoding: str, person_id: str, person_name: str | None,
                  distance: float, asset_count: int):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """UPDATE uploads
               SET encoding=?, person_id=?, person_name=?, distance=?, asset_count=?
               WHERE id=?""",
            (encoding, person_id, person_name, distance, asset_count, upload_id),
        )


def get_recent_uploads(limit: int = 30) -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT id, encoding, person_id, person_name, distance, asset_count, uploaded_at
               FROM uploads ORDER BY uploaded_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
