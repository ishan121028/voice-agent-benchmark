"""Accounts, sign-in sessions and call history (SQLite). Passwords are stored as salted scrypt hashes."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from backend.core.broker import BrokerStore
from backend.core.memory import MemoryStore

SESSION_DAYS = 30
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    mode TEXT NOT NULL,
    started_at TEXT NOT NULL,
    seconds REAL NOT NULL DEFAULT 0,
    topics TEXT NOT NULL DEFAULT ''
);
"""


@dataclass(frozen=True)
class User:
    id: int
    email: str
    name: str


class AuthError(ValueError):
    pass


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
    except ValueError:
        return False
    return hmac.compare_digest(hash_password(password, bytes.fromhex(salt)).split("$")[2], digest)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class AppStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn, self.lock = conn, threading.Lock()
        with self.lock:
            conn.executescript(SCHEMA)
        self.memory = MemoryStore(conn, self.lock)
        self.broker = BrokerStore(conn, self.lock)

    # ---------------------------------------------------------------- accounts
    def user_count(self) -> int:
        with self.lock:
            return self.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def create_user(self, email: str, name: str, password: str) -> User:
        email, name = email.strip().lower(), name.strip()[:80]
        if not EMAIL.match(email):
            raise AuthError("Please enter a valid email address.")
        if not name:
            raise AuthError("Please enter your name.")
        if len(password) < 8:
            raise AuthError("Use a password with at least 8 characters.")
        try:
            with self.lock:
                cur = self.conn.execute(
                    "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (email, name, hash_password(password), _now().isoformat(timespec="seconds")))
        except sqlite3.IntegrityError:
            raise AuthError("That email already has an account. Try signing in.") from None
        return User(int(cur.lastrowid or 0), email, name)

    def authenticate(self, email: str, password: str) -> User:
        with self.lock:
            row = self.conn.execute("SELECT id, email, name, password_hash FROM users WHERE email = ?",
                                    (email.strip().lower(),)).fetchone()
        if row is None:
            hash_password(password)  # same work either way, so timing doesn't reveal which emails exist
            raise AuthError("Wrong email or password.")
        if not verify_password(password, row[3]):
            raise AuthError("Wrong email or password.")
        return User(row[0], row[1], row[2])

    # ---------------------------------------------------------------- sign-in sessions
    def start_session(self, user: User) -> str:
        token = secrets.token_urlsafe(32)
        now = _now()
        with self.lock:
            self.conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(timespec="seconds"),))
            self.conn.execute("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                              (_token_hash(token), user.id,
                               (now + timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")))
        return token

    def user_for(self, token: str | None) -> User | None:
        if not token:
            return None
        with self.lock:
            row = self.conn.execute(
                "SELECT u.id, u.email, u.name FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ? AND s.expires_at > ?",
                (_token_hash(token), _now().isoformat(timespec="seconds"))).fetchone()
        return User(*row) if row else None

    def end_session(self, token: str | None) -> None:
        if token:
            with self.lock:
                self.conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))

    # ---------------------------------------------------------------- calls
    def record_call(self, user_id: int, mode: str, started_at: datetime, seconds: float, topics: list[str]) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO calls (user_id, mode, started_at, seconds, topics) VALUES (?, ?, ?, ?, ?)",
                              (user_id, mode, started_at.isoformat(timespec="seconds"), round(seconds, 1),
                               "|".join(topics)))

    def recent_calls(self, user_id: int, limit: int = 10) -> list[dict[str, object]]:
        with self.lock:
            rows = self.conn.execute("SELECT mode, started_at, seconds, topics FROM calls WHERE user_id = ? "
                                     "ORDER BY id DESC LIMIT ?", (user_id, limit)).fetchall()
        return [{"mode": m, "started_at": s, "seconds": sec, "topics": [t for t in topics.split("|") if t]}
                for m, s, sec, topics in rows]

    def seconds_today_all(self, mode: str) -> float:
        start = _now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
        with self.lock:
            return float(self.conn.execute(
                "SELECT COALESCE(SUM(seconds), 0) FROM calls WHERE mode = ? AND started_at >= ?",
                (mode, start)).fetchone()[0])

    def seconds_today(self, user_id: int, mode: str) -> float:
        start = _now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
        with self.lock:
            return float(self.conn.execute(
                "SELECT COALESCE(SUM(seconds), 0) FROM calls WHERE user_id = ? AND mode = ? AND started_at >= ?",
                (user_id, mode, start)).fetchone()[0])
