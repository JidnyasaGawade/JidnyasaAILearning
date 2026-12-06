"""FastAPI dependencies for the routes in app/api/routes.py."""

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.api.auth import decode_access_token

# tokenUrl makes Swagger's "Authorize" button work against our login route.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")


def get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    """Extracts and validates the bearer token; returns the username."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = decode_access_token(token)
    except jwt.ExpiredSignatureError:
        unauthorized.detail = "Token expired — log in again"
        raise unauthorized from None
    except jwt.InvalidTokenError:
        raise unauthorized from None
    return payload["sub"]
