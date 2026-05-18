import sqlite3
import json
import os
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.getenv("UPLOAD_DIR", "./data"), "chat_history.db")

def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            user_id TEXT,
            title TEXT,
            doc_id TEXT,
            doc_name TEXT,
            topic TEXT,
            created_at TEXT,
            updated_at TEXT
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS messages (
            message_id TEXT PRIMARY KEY,
            session_id TEXT,
            role TEXT,
            content TEXT,
            sources TEXT,
            suggestions TEXT,
            metadata TEXT,
            created_at TEXT,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id)
        )
    ''')
    conn.commit()
    conn.close()

def create_session(user_id: str, title: str, doc_id: str, doc_name: str, topic: str = "") -> str:
    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO sessions (session_id, user_id, title, doc_id, doc_name, topic, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, user_id, title, doc_id, doc_name, topic, now, now)
    )
    conn.commit()
    conn.close()
    return session_id

def add_message(session_id: str, role: str, content: str, sources: List=None, suggestions: List=None, metadata: Dict=None):
    msg_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO messages (message_id, session_id, role, content, sources, suggestions, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (msg_id, session_id, role, content, json.dumps(sources or []), json.dumps(suggestions or []), json.dumps(metadata or {}), now)
    )
    c.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))
    conn.commit()
    conn.close()

def get_sessions(user_id: str) -> List[Dict]:
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM sessions WHERE user_id = ? ORDER BY updated_at DESC", (user_id,))
    rows = c.fetchall()
    
    sessions = []
    for r in rows:
        c.execute("SELECT content FROM messages WHERE session_id = ? AND role = 'user' ORDER BY created_at DESC LIMIT 1", (r["session_id"],))
        last_msg = c.fetchone()
        
        sessions.append({
            "session_id": r["session_id"],
            "title": r["title"],
            "doc_id": r["doc_id"],
            "doc_name": r["doc_name"],
            "topic": r["topic"],
            "updated_at": r["updated_at"],
            "created_at": r["created_at"],
            "last_message": last_msg["content"] if last_msg else "Started conversation"
        })
    conn.close()
    return sessions

def get_session_messages(session_id: str) -> List[Dict]:
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC", (session_id,))
    rows = c.fetchall()
    msgs = []
    for r in rows:
        msgs.append({
            "message_id": r["message_id"],
            "role": r["role"],
            "content": r["content"],
            "sources": json.loads(r["sources"]),
            "suggestions": json.loads(r["suggestions"]),
            "metadata": json.loads(r["metadata"]),
            "created_at": r["created_at"]
        })
    conn.close()
    return msgs

def get_session(session_id: str) -> Optional[Dict]:
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
    r = c.fetchone()
    conn.close()
    if r:
        return dict(r)
    return None

def update_session(session_id: str, title: str=None, topic: str=None):
    conn = get_db()
    c = conn.cursor()
    now = datetime.now().isoformat()
    if title and topic:
        c.execute("UPDATE sessions SET title = ?, topic = ?, updated_at = ? WHERE session_id = ?", (title, topic, now, session_id))
    elif title:
        c.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?", (title, now, session_id))
    elif topic:
        c.execute("UPDATE sessions SET topic = ?, updated_at = ? WHERE session_id = ?", (topic, now, session_id))
    conn.commit()
    conn.close()

def delete_session(session_id: str):
    conn = get_db()
    c = conn.cursor()
    c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    c.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()

init_db()
