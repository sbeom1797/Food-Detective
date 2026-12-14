
import os
import sqlite3

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone

from backend.core.config import PROJECT_ROOT


# ==================================================
# 1. Database Configuration
# ==================================================

DEFAULT_DATABASE_PATH = (

    PROJECT_ROOT

    / "data"

    / "runtime"

    / "food_detective.sqlite3"
)


def get_database_path():

    configured_path = os.getenv(
        "FOOD_DETECTIVE_DATABASE_PATH"
    )

    if configured_path:

        path = Path(configured_path)

        if not path.is_absolute():

            path = PROJECT_ROOT / path

        return path

    return DEFAULT_DATABASE_PATH


# ==================================================
# 2. UTC Timestamp
# ==================================================

def utc_now():

    return datetime.now(

        timezone.utc

    ).isoformat()


# ==================================================
# 3. Database Connection
# ==================================================

def get_connection():

    database_path = get_database_path()

    database_path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    connection = sqlite3.connect(

        str(database_path),

        timeout=10.0
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    connection.execute(
        "PRAGMA busy_timeout = 10000"
    )

    return connection


# ==================================================
# 4. Transaction Context Manager
# ==================================================

@contextmanager
def database_session():

    connection = get_connection()

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


# ==================================================
# 5. Database Initialization
# ==================================================

def initialize_database():

    with database_session() as connection:

        connection.execute(
            "PRAGMA journal_mode = WAL"
        )

        connection.execute(
            "PRAGMA synchronous = NORMAL"
        )

        # ==========================================
        # Comments Table
        # ==========================================

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS comments (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                comment_id TEXT NOT NULL UNIQUE,

                platform TEXT NOT NULL,

                author TEXT,

                comment TEXT NOT NULL,

                content_hash TEXT NOT NULL,

                status TEXT NOT NULL DEFAULT 'pending'

                    CHECK (
                        status IN (
                            'pending',
                            'processing',
                            'completed',
                            'failed',
                            'skipped'
                        )
                    ),

                reply TEXT,

                intent TEXT,

                execution_type TEXT,

                citations TEXT NOT NULL DEFAULT '[]',

                limitations TEXT NOT NULL DEFAULT '[]',

                error_message TEXT,

                retry_count INTEGER NOT NULL DEFAULT 0

                    CHECK (retry_count >= 0),

                latency_ms REAL

                    CHECK (
                        latency_ms IS NULL
                        OR latency_ms >= 0
                    ),

                reply_tone TEXT NOT NULL DEFAULT 'professional'

                    CHECK (
                        reply_tone IN (
                            'professional',
                            'friendly',
                            'concise'
                        )
                    ),

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                completed_at TEXT
            )
            """
        )

        # ==========================================
        # System Settings Table
        # ==========================================

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (

                id INTEGER PRIMARY KEY

                    CHECK (id = 1),

                auto_reply_enabled INTEGER NOT NULL DEFAULT 1

                    CHECK (
                        auto_reply_enabled IN (0, 1)
                    ),

                reply_tone TEXT NOT NULL DEFAULT 'professional'

                    CHECK (
                        reply_tone IN (
                            'professional',
                            'friendly',
                            'concise'
                        )
                    ),

                max_retries INTEGER NOT NULL DEFAULT 2

                    CHECK (
                        max_retries BETWEEN 0 AND 3
                    ),

                updated_at TEXT NOT NULL
            )
            """
        )

        # ==========================================
        # Indexes
        # ==========================================

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
                idx_comments_status

            ON comments(status)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
                idx_comments_created_at

            ON comments(created_at DESC)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
                idx_comments_platform

            ON comments(platform)
            """
        )

        # ==========================================
        # Default System Settings
        # ==========================================

        connection.execute(
            """
            INSERT OR IGNORE INTO settings (

                id,

                auto_reply_enabled,

                reply_tone,

                max_retries,

                updated_at

            )

            VALUES (?, ?, ?, ?, ?)
            """,

            (
                1,

                1,

                "professional",

                2,

                utc_now()
            )
        )

    return get_database_path()


# ==================================================
# 6. Database Health Information
# ==================================================

def get_database_health():

    with database_session() as connection:

        integrity = connection.execute(
            "PRAGMA quick_check"
        ).fetchone()[0]

        journal_mode = connection.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0]

        tables = connection.execute(
            """
            SELECT name

            FROM sqlite_master

            WHERE type = 'table'

            AND name NOT LIKE 'sqlite_%'

            ORDER BY name
            """
        ).fetchall()

        comment_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM comments
            """
        ).fetchone()[0]

    return {

        "status": (
            "healthy"
            if integrity == "ok"
            else "unhealthy"
        ),

        "database": "SQLite",

        "sqlite_version": sqlite3.sqlite_version,

        "integrity": integrity,

        "journal_mode": journal_mode,

        "tables": [
            row["name"]
            for row in tables
        ],

        "comment_count": comment_count
    }


# ==================================================
# 7. Standalone Initialization
# ==================================================

if __name__ == "__main__":

    path = initialize_database()

    print("Database Path:", path)

    print("Database Health:", get_database_health())

    print("DATABASE INITIALIZATION: COMPLETE")
