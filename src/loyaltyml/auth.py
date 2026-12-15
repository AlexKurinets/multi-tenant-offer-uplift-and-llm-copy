"""Signed request tokens: brand_id.expiry.signature, HMAC-SHA256 over "brand_id.expiry".

The API reads the brand only from a token whose signature checks out, then sets app.brand_id for the request's
transaction. Nothing in a request body or URL can choose the tenant.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import time


class InvalidToken(Exception):
    pass


def _sign(payload: str, secret: str) -> str:
    mac = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac).decode().rstrip("=")


def make_token(brand_id: int, secret: str, ttl_s: int = 3600, now: float | None = None) -> str:
    exp = int((now or time.time()) + ttl_s)
    payload = f"{int(brand_id)}.{exp}"
    return f"{payload}.{_sign(payload, secret)}"


def verify_token(token: str, secret: str, now: float | None = None) -> int:
    try:
        brand, exp, sig = token.split(".")
        payload = f"{int(brand)}.{int(exp)}"
    except ValueError as e:
        raise InvalidToken("malformed token") from e
    if not hmac.compare_digest(sig, _sign(payload, secret)):
        raise InvalidToken("bad signature")
    if int(exp) < (now or time.time()):
        raise InvalidToken("expired")
    return int(brand)
