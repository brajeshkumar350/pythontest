from __future__ import annotations

import hashlib
from typing import Iterable

import httpx

from trading_agent.config import get_settings


def news_fingerprint(symbol: str, news: Iterable[dict[str, str]]) -> str:
    items = sorted(
        f"{item.get('title', '')}|{item.get('url', '')}"
        for item in news
    )
    return hashlib.sha256(f"{symbol.upper()}:{'|'.join(items)}".encode()).hexdigest()


def send_twilio_sms(message: str) -> dict:
    settings = get_settings()
    required = (
        settings.twilio_account_sid,
        settings.twilio_auth_token,
        settings.twilio_from_number,
        settings.sms_to_number,
    )
    if not all(required):
        return {"sent": False, "reason": "Twilio SMS settings are incomplete."}

    url = (
        "https://api.twilio.com/2010-04-01/Accounts/"
        f"{settings.twilio_account_sid}/Messages.json"
    )
    try:
        response = httpx.post(
            url,
            auth=(settings.twilio_account_sid, settings.twilio_auth_token),
            data={
                "From": settings.twilio_from_number,
                "To": settings.sms_to_number,
                "Body": message[:1500],
            },
            timeout=20,
        )
        if response.is_success:
            payload = response.json()
            return {"sent": True, "sid": payload.get("sid")}
        return {"sent": False, "reason": f"Twilio HTTP {response.status_code}"}
    except (httpx.HTTPError, ValueError) as exc:
        return {"sent": False, "reason": str(exc)}


def send_news_sms(symbol: str, news: Iterable[dict[str, str]]) -> dict:
    settings = get_settings()
    if not settings.sms_enabled:
        return {"sent": False, "reason": "SMS alerts are disabled."}
    if settings.sms_provider.lower() != "twilio":
        return {"sent": False, "reason": f"Unsupported SMS provider: {settings.sms_provider}"}

    usable = [
        item
        for item in news
        if item.get("title")
        and item.get("title") not in {"Research disabled", "Research unavailable"}
    ]
    if not usable:
        return {"sent": False, "reason": "No share news to alert."}

    headlines = "; ".join(item["title"] for item in usable[:3])
    message = f"{symbol.upper()} news alert: {headlines}"
    return send_twilio_sms(message)
