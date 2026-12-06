"""JWT issuing and verification, plus the seeded demo user.

What this is: enough auth to show why an API needs it — token issue,
verification, expiry, and a dependency that protects routes.
What this is not: a production identity system. There is one user, from env
vars; a real system would use an identity provider (Entra ID, Auth0, ...).
"""

import hmac
from datetime import UTC, datetime, timedelta

import jwt

from app.core.config import get_settings


def authenticate_user(username: str, password: str) -> bool:
    s = get_settings()
    # compare_digest: constant-time comparison, so response timing doesn't
    # leak how many characters of the password were right.
    return hmac.compare_digest(username.encode(), s.demo_username.encode()) and hmac.compare_digest(
        password.encode(), s.demo_password.encode()
    )


def create_access_token(subject: str) -> str:
    s = get_settings()
    now = datetime.now(UTC)
    payload = {"sub": subject, "iat": now, "exp": now + timedelta(minutes=s.jwt_expire_minutes)}
    return jwt.encode(payload, s.jwt_secret_key, algorithm=s.jwt_algorithm)


def decode_access_token(token: str) -> dict:
    """Raises jwt.ExpiredSignatureError / jwt.InvalidTokenError on failure."""
    s = get_settings()
    # Pin the accepted algorithm list — never trust the token's own header.
    return jwt.decode(
        token, s.jwt_secret_key, algorithms=[s.jwt_algorithm], options={"require": ["exp", "sub"]}
    )
