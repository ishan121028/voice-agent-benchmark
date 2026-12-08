"""Long-term memory per user: notes the agent was asked to keep, and companies discussed in earlier calls.

Stored in SQLite so it survives restarts. Recalled into every turn's context, so both voice modes (cascade and live,
which share the research workflow) use it. Memory is context, never evidence: figures are always fetched fresh.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MAX_NOTES = 50
MAX_TOPICS = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('note', 'topic')),
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memories_user ON memories (user_id, kind, id);
"""


@dataclass(frozen=True)
class Memory:
    id: int
    kind: str  # note: something the user asked to keep; topic: a company discussed in an earlier call
    text: str
    created_at: str


def connect(path: str | Path) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL" if str(path) != ":memory:" else "PRAGMA journal_mode=MEMORY")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


_FILLER = {"that", "the", "a", "an", "i", "im", "my", "me", "about", "is", "am", "are", "own", "owns", "have", "has",
           "like", "likes", "prefer", "prefers", "user", "their", "shares", "stock", "stocks"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().rstrip(".")).lower()


class MemoryStore:
    def __init__(self, conn: sqlite3.Connection, lock: threading.Lock | None = None) -> None:
        self.conn, self.lock = conn, lock or threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    def recall(self, user_id: int, kind: str | None = None) -> list[Memory]:
        sql = "SELECT id, kind, text, created_at FROM memories WHERE user_id = ?"
        args: list[object] = [user_id]
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        with self.lock:
            rows = self.conn.execute(sql + " ORDER BY id DESC", args).fetchall()
        return [Memory(*r) for r in rows]

    def add(self, user_id: int, text: str, kind: str = "note") -> Memory:
        """Save a memory. A note equal to an existing one, or a topic already held, moves to the top instead."""
        text = re.sub(r"\s+", " ", text).strip()
        cap = MAX_NOTES if kind == "note" else MAX_TOPICS
        with self.lock:
            for mid, existing in self.conn.execute(
                    "SELECT id, text FROM memories WHERE user_id = ? AND kind = ?", (user_id, kind)).fetchall():
                if _norm(existing) == _norm(text):
                    self.conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
            cur = self.conn.execute("INSERT INTO memories (user_id, kind, text, created_at) VALUES (?, ?, ?, ?)",
                                    (user_id, kind, text, _now()))
            self.conn.execute(
                "DELETE FROM memories WHERE user_id = ? AND kind = ? AND id NOT IN "
                "(SELECT id FROM memories WHERE user_id = ? AND kind = ? ORDER BY id DESC LIMIT ?)",
                (user_id, kind, user_id, kind, cap))
            row = self.conn.execute("SELECT id, kind, text, created_at FROM memories WHERE id = ?",
                                    (cur.lastrowid,)).fetchone()
        return Memory(*row)

    def delete(self, user_id: int, memory_id: int) -> bool:
        with self.lock:
            cur = self.conn.execute("DELETE FROM memories WHERE user_id = ? AND id = ?", (user_id, memory_id))
        return cur.rowcount > 0

    def forget_matching(self, user_id: int, about: str) -> list[str]:
        """Delete notes that mention every key word of `about` (case-insensitive; "Apple" matches "Apple's")."""
        words = set(re.findall(r"[a-z0-9]+", about.lower())) - _FILLER
        if not words:
            return []
        removed = []
        for m in self.recall(user_id, "note"):
            have = re.findall(r"[a-z0-9]+", m.text.lower())
            if all(any(h.startswith(w) for h in have) for w in words) and self.delete(user_id, m.id):
                removed.append(m.text)
        return removed


class UserMemory:
    """One user's memory, as the research workflow sees it."""

    def __init__(self, store: MemoryStore, user_id: int) -> None:
        self.store, self.user_id = store, user_id

    def remember(self, note: str) -> Memory:
        return self.store.add(self.user_id, note, "note")

    def forget(self, about: str) -> list[str]:
        return self.store.forget_matching(self.user_id, about)

    def note_topics(self, names: list[str]) -> None:
        for name in names:
            self.store.add(self.user_id, name, "topic")

    def prompt(self) -> str | None:
        """What to tell the model about this user, or None when there is nothing yet."""
        notes = [m.text for m in self.store.recall(self.user_id, "note")]
        topics = [m.text for m in self.store.recall(self.user_id, "topic")]
        if not notes and not topics:
            return None
        parts = ["What you remember about this user from earlier calls (use it naturally when relevant, don't recite"
                 " it, and never state figures from memory: fetch fresh data)."]
        if notes:
            parts.append("Notes: " + "; ".join(notes) + ".")
        if topics:
            parts.append("Companies they asked about before, most recent first: " + ", ".join(topics) + ".")
        return " ".join(parts)
