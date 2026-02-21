"""
backend/database.py — SQLite logging for all queries and responses
"""

import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Any, Optional


DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "queries.db")


def init_db():
    """Initialize SQLite database with required tables."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS queries (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            question    TEXT NOT NULL,
            language    TEXT DEFAULT 'en',
            en_question TEXT,
            answer      TEXT,
            sources     TEXT,
            llm_used    TEXT DEFAULT 'fallback',
            response_ms INTEGER DEFAULT 0
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            query_id   INTEGER REFERENCES queries(id),
            rating     INTEGER,  -- 1=thumbs up, -1=thumbs down
            comment    TEXT,
            timestamp  TEXT
        )
    """)

    conn.commit()
    conn.close()
    print("✅ Database initialized: data/queries.db")


def log_query(
    question: str,
    language: str,
    en_question: str,
    answer: str,
    sources: List[str],
    llm_used: str = "fallback",
    response_ms: int = 0
) -> int:
    """Log a query+response to the database. Returns inserted row ID."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO queries (timestamp, question, language, en_question, answer, sources, llm_used, response_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.utcnow().isoformat(),
            question,
            language,
            en_question,
            answer,
            ", ".join(sources),
            llm_used,
            response_ms
        ))
        row_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return row_id
    except Exception as e:
        print(f"❌ DB log error: {e}")
        return -1


def get_recent_queries(limit: int = 20) -> List[Dict[str, Any]]:
    """Fetch recent queries from the database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM queries ORDER BY id DESC LIMIT ?
        """, (limit,))
        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return rows
    except Exception as e:
        print(f"❌ DB fetch error: {e}")
        return []


def get_stats() -> Dict[str, Any]:
    """Get database statistics."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM queries")
        total = cursor.fetchone()[0]

        cursor.execute("SELECT language, COUNT(*) FROM queries GROUP BY language ORDER BY COUNT(*) DESC")
        lang_counts = dict(cursor.fetchall())

        cursor.execute("SELECT AVG(response_ms) FROM queries WHERE response_ms > 0")
        avg_ms = cursor.fetchone()[0] or 0

        conn.close()
        return {
            "total_queries": total,
            "language_breakdown": lang_counts,
            "avg_response_ms": round(avg_ms, 1)
        }
    except Exception as e:
        return {"total_queries": 0, "error": str(e)}
