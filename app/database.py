import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from .config import settings

def connect():
    Path(settings.database_path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(settings.database_path)
    db.row_factory = sqlite3.Row
    return db

def init_db():
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, summary TEXT DEFAULT ''
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
        )""")

def create_session(session_id):
    with connect() as db:
        db.execute("INSERT INTO sessions(id, created_at) VALUES (?, ?)",
                   (session_id, datetime.now(timezone.utc).isoformat()))

def session_exists(session_id):
    with connect() as db:
        return db.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is not None

def add_message(session_id, role, content):
    with connect() as db:
        db.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                   (session_id, role, content, datetime.now(timezone.utc).isoformat()))

def get_messages(session_id):
    with connect() as db:
        rows = db.execute("SELECT role, content, created_at FROM messages WHERE session_id=? ORDER BY id",
                          (session_id,)).fetchall()
        return [dict(r) for r in rows]

def get_summary(session_id):
    with connect() as db:
        row = db.execute("SELECT summary FROM sessions WHERE id=?", (session_id,)).fetchone()
        return row["summary"] if row else ""

def set_summary(session_id, summary):
    with connect() as db:
        db.execute("UPDATE sessions SET summary=? WHERE id=?", (summary, session_id))

def list_sessions():
    with connect() as db:
        rows = db.execute("""SELECT s.id, s.created_at, COUNT(m.id) AS message_count
            FROM sessions s LEFT JOIN messages m ON s.id=m.session_id
            GROUP BY s.id ORDER BY s.created_at DESC""").fetchall()
        return [dict(r) for r in rows]

def delete_session(session_id):
    with connect() as db:
        db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
