"""
Database module for user management using SQLite.
Stores usernames, SHA-256 hashed passwords, roles, and timestamps.
"""

import hashlib
import sqlite3
from datetime import datetime

DB_PATH = "users.db"


def _get_connection() -> sqlite3.Connection:
    """Get a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """
    Initialize the database — create the users table if it doesn't exist
    and seed the default admin account.
    """
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT    UNIQUE NOT NULL,
            password_hash TEXT    NOT NULL,
            role          TEXT    DEFAULT 'user',
            created_at    TEXT    DEFAULT (datetime('now'))
        )
        """
    )
    # ⚠️  Default demo admin — REPLACE before production!
    admin_hash = hashlib.sha256("admin123".encode()).hexdigest()
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
            ("admin", admin_hash, "admin"),
        )
    except sqlite3.IntegrityError:
        pass  # Already exists
    conn.commit()
    conn.close()


def add_user(username: str, password: str, role: str = "user") -> bool:
    """Register a new user. Returns True on success, False if username taken."""
    conn = _get_connection()
    cursor = conn.cursor()
    password_hash = hashlib.sha256(password.encode()).hexdigest()
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
            (username, password_hash, role),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def verify_user(username: str, password: str) -> dict | None:
    """Verify credentials. Returns user dict on success, None on failure."""
    conn = _get_connection()
    cursor = conn.cursor()
    password_hash = hashlib.sha256(password.encode()).hexdigest()
    cursor.execute(
        "SELECT id, username, role, created_at FROM users WHERE username = ? AND password_hash = ?",
        (username, password_hash),
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_users() -> list[dict]:
    """Return all users (without password hashes)."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, role, created_at FROM users ORDER BY id")
    users = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return users


def delete_user(username: str) -> bool:
    """Delete a user by username. Returns True if a row was removed."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users WHERE username = ? AND username != 'admin'", (username,))
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


def update_password(username: str, new_password: str) -> bool:
    """Update a user's password. Returns True on success."""
    conn = _get_connection()
    cursor = conn.cursor()
    password_hash = hashlib.sha256(new_password.encode()).hexdigest()
    cursor.execute(
        "UPDATE users SET password_hash = ? WHERE username = ?",
        (password_hash, username),
    )
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


def update_role(username: str, new_role: str) -> bool:
    """Update a user's role. Returns True on success."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE users SET role = ? WHERE username = ?",
        (new_role, username),
    )
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


def get_user_count() -> int:
    """Return total number of registered users."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) as cnt FROM users")
    count = cursor.fetchone()["cnt"]
    conn.close()
    return count
