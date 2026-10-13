import os
import sqlite3
from datetime import datetime

# Resolve database file path in the project's data directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "cardiosense.db")


def get_db_connection():
    """
    Returns an open SQLite database connection with row factory enabled.
    """
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """
    Initializes database tables for users, authenticated sessions, and clinical assessments.
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    # Users Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # Authenticated Sessions Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
    """)

    # User Assessment History Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            risk_score REAL NOT NULL,
            risk_tier TEXT NOT NULL,
            age REAL NOT NULL,
            gender INTEGER NOT NULL,
            ap_hi INTEGER NOT NULL,
            ap_lo INTEGER NOT NULL,
            cholesterol INTEGER NOT NULL,
            gluc INTEGER NOT NULL,
            bmi REAL NOT NULL,
            mode TEXT NOT NULL,
            factors_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
    """)

    conn.commit()
    conn.close()


# Ensure tables are created when module is imported
init_db()
