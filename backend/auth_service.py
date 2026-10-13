import hashlib
import hmac
import json
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List

from backend.database import get_db_connection


def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    """
    Hashes a plain-text password using PBKDF2-HMAC-SHA256 with 100,000 iterations.
    Returns (hex_hash, hex_salt).
    """
    if salt is None:
        salt = secrets.token_hex(16)
    
    salt_bytes = bytes.fromhex(salt)
    key = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt_bytes,
        100_000
    )
    return key.hex(), salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    """
    Verifies a password against the stored hash and salt using constant-time comparison.
    """
    computed_hash, _ = hash_password(password, salt)
    return hmac.compare_digest(computed_hash, stored_hash)


class AuthService:
    """
    Service managing user accounts, authentication sessions, and assessment persistence.
    """

    @staticmethod
    def register_user(name: str, email: str, password: str) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Registers a new user and creates an active session.
        Returns (user_dict, session_token) or raises ValueError if email exists.
        """
        email_clean = email.strip().lower()
        name_clean = name.strip()

        if not name_clean:
            raise ValueError("Full name is required.")
        if not email_clean or "@" not in email_clean:
            raise ValueError("Valid email address is required.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters.")

        password_hash, salt = hash_password(password)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute(
                "INSERT INTO users (email, name, password_hash, salt) VALUES (?, ?, ?, ?)",
                (email_clean, name_clean, password_hash, salt)
            )
            user_id = cursor.lastrowid

            token = secrets.token_urlsafe(32)
            expires_at = datetime.utcnow() + timedelta(days=7)
            cursor.execute(
                "INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
                (token, user_id, expires_at.isoformat())
            )

            conn.commit()

            user_data = {
                "id": user_id,
                "name": name_clean,
                "email": email_clean,
                "created_at": datetime.utcnow().isoformat()
            }
            return user_data, token
        except Exception as e:
            conn.rollback()
            if "UNIQUE constraint failed" in str(e) or "users.email" in str(e):
                raise ValueError("An account with this email address already exists.")
            raise e
        finally:
            conn.close()

    @staticmethod
    def login_user(email: str, password: str) -> tuple[Dict[str, Any], str]:
        """
        Authenticates a user by email and password, creating a new session token.
        """
        email_clean = email.strip().lower()
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("SELECT id, name, email, password_hash, salt, created_at FROM users WHERE email = ?", (email_clean,))
            row = cursor.fetchone()
            if not row:
                raise ValueError("Invalid email or password.")

            if not verify_password(password, row["password_hash"], row["salt"]):
                raise ValueError("Invalid email or password.")

            user_id = row["id"]
            token = secrets.token_urlsafe(32)
            expires_at = datetime.utcnow() + timedelta(days=7)
            cursor.execute(
                "INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
                (token, user_id, expires_at.isoformat())
            )
            conn.commit()

            user_data = {
                "id": user_id,
                "name": row["name"],
                "email": row["email"],
                "created_at": row["created_at"]
            }
            return user_data, token
        finally:
            conn.close()

    @staticmethod
    def get_user_by_token(token: str) -> Optional[Dict[str, Any]]:
        """
        Resolves an active user from an authentication token if unexpired.
        """
        if not token:
            return None

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT u.id, u.name, u.email, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON s.user_id = u.id
                WHERE s.token = ?
            """, (token,))
            row = cursor.fetchone()
            if not row:
                return None

            expires_at = datetime.fromisoformat(row["expires_at"])
            if datetime.utcnow() > expires_at:
                cursor.execute("DELETE FROM sessions WHERE token = ?", (token,))
                conn.commit()
                return None

            return {
                "id": row["id"],
                "name": row["name"],
                "email": row["email"],
                "created_at": row["created_at"]
            }
        finally:
            conn.close()

    @staticmethod
    def logout(token: str) -> bool:
        """
        Invalidates a session token.
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
            return True
        finally:
            conn.close()

    @staticmethod
    def save_assessment(user_id: int, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Persists a clinical assessment associated with an authenticated user account.
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        factors_json = json.dumps(data.get("factors", []))

        try:
            cursor.execute("""
                INSERT INTO user_assessments (
                    user_id, risk_score, risk_tier, age, gender, ap_hi, ap_lo,
                    cholesterol, gluc, bmi, mode, factors_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id,
                float(data.get("risk_score", 0.0)),
                str(data.get("risk_tier", "Unknown")),
                float(data.get("age", 0.0)),
                int(data.get("gender", 1)),
                int(data.get("ap_hi", 120)),
                int(data.get("ap_lo", 80)),
                int(data.get("cholesterol", 1)),
                int(data.get("gluc", 1)),
                float(data.get("bmi", 22.0)),
                str(data.get("mode", "online")),
                factors_json
            ))
            record_id = cursor.lastrowid
            conn.commit()

            return {
                "id": record_id,
                "user_id": user_id,
                "risk_score": data.get("risk_score"),
                "risk_tier": data.get("risk_tier"),
                "created_at": datetime.utcnow().isoformat()
            }
        finally:
            conn.close()

    @staticmethod
    def get_user_assessments(user_id: int) -> List[Dict[str, Any]]:
        """
        Retrieves all historical assessments for the specified user ordered by timestamp descending.
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT id, user_id, risk_score, risk_tier, age, gender, ap_hi, ap_lo,
                       cholesterol, gluc, bmi, mode, factors_json, created_at
                FROM user_assessments
                WHERE user_id = ?
                ORDER BY id DESC
            """, (user_id,))
            rows = cursor.fetchall()

            records = []
            for row in rows:
                factors = []
                if row["factors_json"]:
                    try:
                        factors = json.loads(row["factors_json"])
                    except Exception:
                        factors = []

                records.append({
                    "id": row["id"],
                    "risk_score": row["risk_score"],
                    "risk_tier": row["risk_tier"],
                    "age": row["age"],
                    "gender": row["gender"],
                    "ap_hi": row["ap_hi"],
                    "ap_lo": row["ap_lo"],
                    "cholesterol": row["cholesterol"],
                    "gluc": row["gluc"],
                    "bmi": row["bmi"],
                    "mode": row["mode"],
                    "factors": factors,
                    "created_at": row["created_at"]
                })
            return records
        finally:
            conn.close()

    @staticmethod
    def get_user_summary(user_id: int) -> Dict[str, Any]:
        """
        Calculates summary metrics and trend highlights for the authenticated patient dashboard.
        """
        assessments = AuthService.get_user_assessments(user_id)
        if not assessments:
            return {
                "total_assessments": 0,
                "latest_assessment": None,
                "avg_risk": 0.0,
                "latest_bp": "Not recorded",
                "risk_status": "No records"
            }

        latest = assessments[0]
        avg_risk = sum(a["risk_score"] for a in assessments) / len(assessments)

        return {
            "total_assessments": len(assessments),
            "latest_assessment": latest,
            "avg_risk": round(avg_risk, 4),
            "latest_bp": f"{latest['ap_hi']}/{latest['ap_lo']} mmHg",
            "risk_status": latest["risk_tier"]
        }
