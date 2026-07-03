"""
Discord webhook integration for pet detection alerts.
"""
from __future__ import annotations

import json
import time
import requests

_last_sent: float = 0.0
_COOLDOWN_SECONDS = 60.0

_ALARM_BAR = "🚨 🚨 🚨 🚨 🚨"
_TENOR_GIF = "https://media.tenor.com/piCXvK3ABIUAAAAd/be-doo-be-doo-minion.gif"


def _build_payload(message: str) -> dict:
    return {
        "content": f"{_ALARM_BAR}\n{message}\n{_ALARM_BAR}",
        "embeds": [
            {
                "image": {"url": _TENOR_GIF},
                "color": 0xFF0000,
            }
        ],
    }


def send_discord_alert(
    webhook_url: str,
    message: str,
    image_bytes: bytes | None = None,
    cooldown: float = _COOLDOWN_SECONDS,
) -> bool:
    """POST an alert to a Discord webhook. Returns True if sent, False if skipped/failed.

    Enforces a module-level cooldown so rapid detections don't spam the channel.
    Pass cooldown=0 to bypass (e.g., for image inference one-shots).
    """
    global _last_sent

    if not webhook_url:
        return False

    now = time.time()
    if cooldown > 0 and (now - _last_sent) < cooldown:
        return False

    payload = _build_payload(message)

    try:
        if image_bytes:
            # payload_json + file in multipart so embeds work alongside attachment
            resp = requests.post(
                webhook_url,
                data={"payload_json": json.dumps(payload)},
                files={"file": ("deteccion.jpg", image_bytes, "image/jpeg")},
                timeout=5,
            )
        else:
            resp = requests.post(webhook_url, json=payload, timeout=5)
        resp.raise_for_status()
        _last_sent = now
        return True
    except Exception:
        return False


def reset_cooldown() -> None:
    """Force next call to send regardless of cooldown (e.g., on new video session)."""
    global _last_sent
    _last_sent = 0.0
