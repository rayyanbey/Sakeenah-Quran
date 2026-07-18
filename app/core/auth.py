from typing import Optional

import requests

from app.config import settings
from app.core.redis_client import get_redis

TOKEN_KEY = "qf_access_token"
TOKEN_TTL_SECONDS = 55 * 60


def get_access_token() -> str:
    redis_client = None
    try:
        redis_client = get_redis()
        cached = redis_client.get(TOKEN_KEY)
        if cached:
            return cached.decode("utf-8")
    except Exception:
        # Redis is optional for local dev; continue without cache.
        redis_client = None

    response = requests.post(
        settings.token_url,
        auth=(settings.qf_client_id, settings.qf_client_secret),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={"grant_type": "client_credentials", "scope": "content"},
        timeout=30,
    )
    response.raise_for_status()

    token = response.json().get("access_token")
    if not token:
        raise RuntimeError("Quran Foundation token response missing access_token")

    if redis_client is not None:
        try:
            redis_client.setex(TOKEN_KEY, TOKEN_TTL_SECONDS, token)
        except Exception:
            # Best-effort cache write.
            pass
    return token


def auth_headers(token: Optional[str] = None) -> dict:
    return {
        "x-auth-token": token or get_access_token(),
        "x-client-id": settings.qf_client_id,
    }
