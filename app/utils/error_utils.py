"""Safe error extraction and secret scrubbing helpers for Gemini / Veo SDK calls."""

import re
from typing import Iterable, Optional

_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")


def scrub_secrets(text: str, extra_secrets: Iterable[Optional[str]] = ()) -> str:
    """Remove Google API keys and any caller-supplied secret values from text."""
    cleaned = _GOOGLE_KEY_RE.sub("[REDACTED]", text)
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def extract_sdk_error_details(
    exc: Exception,
    *,
    extra_secrets: Iterable[Optional[str]] = (),
    max_length: int = 280,
) -> tuple[Optional[int], str]:
    """Extract (status_code, sanitized_message) from google-genai v1 or GAOS errors."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(exc, "code", None)
    if not isinstance(status_code, int):
        status_code = None

    message: Optional[str] = None
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict) and isinstance(err_obj.get("message"), str):
            message = err_obj["message"]
        elif isinstance(body.get("message"), str):
            message = body["message"]

    if not message:
        resp_json = getattr(exc, "response_json", None)
        if isinstance(resp_json, dict):
            err_obj = resp_json.get("error")
            if isinstance(err_obj, dict) and isinstance(err_obj.get("message"), str):
                message = err_obj["message"]

    if not message:
        message = str(exc) or exc.__class__.__name__

    message = " ".join(scrub_secrets(message, extra_secrets).split())
    if len(message) > max_length:
        message = message[: max_length - 3] + "..."

    return status_code, message
