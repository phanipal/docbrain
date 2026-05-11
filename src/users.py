"""Minimal user store — SQLite, bcrypt-hashed passwords."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import bcrypt

log = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/users.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);
"""


@dataclass
class User:
    username: str
    password_hash: str
    created_at: str
    is_active: bool = True


class UserStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def create(self, username: str, password: str) -> User:
        if self.get(username):
            raise ValueError(f"username already exists: {username}")
        if len(password) < 8:
            raise ValueError("password must be at least 8 characters")

        pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        now = datetime.utcnow().isoformat()
        with self._conn() as c:
            c.execute(
                "INSERT INTO users (username, password_hash, created_at, is_active) VALUES (?, ?, ?, 1)",
                (username, pw_hash, now),
            )
        log.info("user created: %s", username)
        return User(username=username, password_hash=pw_hash, created_at=now, is_active=True)

    def get(self, username: str) -> User | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if not row:
            return None
        return User(
            username=row["username"],
            password_hash=row["password_hash"],
            created_at=row["created_at"],
            is_active=bool(row["is_active"]),
        )

    def verify(self, username: str, password: str) -> User | None:
        user = self.get(username)
        if not user or not user.is_active:
            return None
        if bcrypt.checkpw(password.encode(), user.password_hash.encode()):
            return user
        return None

    def deactivate(self, username: str) -> bool:
        with self._conn() as c:
            cur = c.execute("UPDATE users SET is_active = 0 WHERE username = ?", (username,))
        return cur.rowcount > 0

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
