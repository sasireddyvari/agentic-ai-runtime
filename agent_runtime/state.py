import json
import sqlite3
from contextlib import closing
from pathlib import Path


class CheckpointConflict(RuntimeError):
    pass


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, version INTEGER NOT NULL, state TEXT NOT NULL
            )""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def load(self, session_id: str):
        with closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT version, state FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def save(self, session_id: str, version: int, state: dict) -> int:
        payload = json.dumps(state, allow_nan=False)
        with closing(self._connect()) as db, db:
            if version == 0:
                cursor = db.execute(
                    "INSERT OR IGNORE INTO sessions VALUES (?, 1, ?)",
                    (session_id, payload),
                )
            else:
                cursor = db.execute(
                    "UPDATE sessions SET version = version + 1, state = ? "
                    "WHERE id = ? AND version = ?", (payload, session_id, version)
                )
            if cursor.rowcount != 1:
                raise CheckpointConflict("Session changed by another worker")
        return version + 1
