"""
Observability — local SQLite tracer.
Stores every agent run: inputs, outputs, classifications, tool thoughts,
latency, and flags. Query with the CLI or the /traces API endpoint.
"""
import json
import time
import sqlite3
import uuid
from pathlib import Path
from config.settings import get_settings

settings = get_settings()


class Tracer:
    def __init__(self, db_path: str = None):
        self._db = Path(db_path or settings.trace_db_path)
        self._db.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS traces (
                    id          TEXT PRIMARY KEY,
                    session_id  TEXT,
                    ts          REAL,
                    user_input  TEXT,
                    response    TEXT,
                    intent      TEXT,
                    urgency     TEXT,
                    sentiment   TEXT,
                    thoughts    TEXT,
                    iterations  INTEGER,
                    latency_ms  INTEGER,
                    flagged     INTEGER
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS errors (
                    id          TEXT PRIMARY KEY,
                    session_id  TEXT,
                    ts          REAL,
                    error_type  TEXT,
                    message     TEXT,
                    context     TEXT
                )
            """)

    def _connect(self):
        return sqlite3.connect(str(self._db))

    def log(
        self,
        session_id: str,
        user_input: str,
        response: str,
        classification: dict,
        thoughts: list,
        iterations: int,
        flagged: bool,
        latency_ms: int = 0,
    ):
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(uuid.uuid4()),
                    session_id,
                    time.time(),
                    user_input[:500],
                    response[:1000],
                    classification.get("intent", ""),
                    classification.get("urgency", ""),
                    classification.get("sentiment", ""),
                    json.dumps(thoughts),
                    iterations,
                    latency_ms,
                    int(flagged),
                ),
            )

    def log_error(self, session_id: str, error_type: str, message: str, context: dict = None):
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO errors VALUES (?,?,?,?,?,?)""",
                (
                    str(uuid.uuid4()),
                    session_id,
                    time.time(),
                    error_type,
                    message[:500],
                    json.dumps(context or {}),
                ),
            )

    def get_recent(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM traces ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
            flagged = conn.execute("SELECT COUNT(*) FROM traces WHERE flagged=1").fetchone()[0]
            avg_iter = conn.execute("SELECT AVG(iterations) FROM traces").fetchone()[0] or 0
            intent_counts = conn.execute(
                "SELECT intent, COUNT(*) as c FROM traces GROUP BY intent ORDER BY c DESC"
            ).fetchall()
        return {
            "total_conversations": total,
            "flagged_responses": flagged,
            "avg_react_iterations": round(avg_iter, 2),
            "intent_distribution": {row[0]: row[1] for row in intent_counts},
        }

    def get_session(self, session_id: str) -> list[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM traces WHERE session_id=? ORDER BY ts", (session_id,)
            ).fetchall()
        return [dict(r) for r in rows]
