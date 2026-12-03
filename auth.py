import os
import hmac
import hashlib
import secrets
import sqlite3
from pathlib import Path

DB_PATH = os.getenv("NEXORA_DB_PATH", "nexora.db")
ITERATIONS = 310_000


def get_connection():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_auth_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)

    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        ITERATIONS
    )

    return derived.hex(), salt


def verify_password(password, stored_hash, salt):
    calculated_hash, _ = hash_password(password, salt)
    return hmac.compare_digest(calculated_hash, stored_hash)


def register_user(username, email, password):
    username = username.strip()
    email = email.strip().lower()

    if len(username) < 3:
        return False, "Username must contain at least 3 characters."

    if "@" not in email or "." not in email:
        return False, "Please enter a valid email address."

    if len(password) < 10:
        return False, "Password must contain at least 10 characters."

    if not any(c.isupper() for c in password):
        return False, "Password must include an uppercase letter."

    if not any(c.islower() for c in password):
        return False, "Password must include a lowercase letter."

    if not any(c.isdigit() for c in password):
        return False, "Password must include a number."

    password_hash, salt = hash_password(password)

    try:
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO users
                (username, email, password_hash, salt, role)
                VALUES (?, ?, ?, ?, 'user')
            """, (username, email, password_hash, salt))
            conn.commit()

        return True, "Account created successfully."

    except sqlite3.IntegrityError:
        return False, "Username or email already exists."


def login_user(username, password):
    username = username.strip()

    with get_connection() as conn:
        row = conn.execute("""
            SELECT id, username, email, password_hash, salt, role
            FROM users
            WHERE username = ? OR email = ?
        """, (username, username.lower())).fetchone()

    if not row:
        return None

    user_id, name, email, stored_hash, salt, role = row

    if verify_password(password, stored_hash, salt):
        return {
            "id": user_id,
            "username": name,
            "email": email,
            "role": role
        }

    return None


def create_admin_from_secrets(username, email, password):
    if not username or not email or not password:
        return

    with get_connection() as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE email = ?",
            (email.lower(),)
        ).fetchone()

        if existing:
            return

        password_hash, salt = hash_password(password)

        conn.execute("""
            INSERT INTO users
            (username, email, password_hash, salt, role)
            VALUES (?, ?, ?, ?, 'admin')
        """, (
            username,
            email.lower(),
            password_hash,
            salt
        ))
        conn.commit()


def get_all_users():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id, username, email, role, created_at
            FROM users
            ORDER BY id DESC
        """).fetchall()

    return rows
