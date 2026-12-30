import asyncio
import base64
import binascii
import ipaddress
import re
import socket
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx

from app.schemas.pipeline import SupportedImageMime

_DATA_URI_RE = re.compile(
    r"^data:(?P<mime>image/[a-zA-Z0-9.+-]+);base64,(?P<data>.*)$",
    re.DOTALL,
)

_BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}
_MAX_REDIRECTS = 3


class FrameValidationError(ValueError):
    """Raised when a reference frame fails format, size, or security validation."""


class ReferenceFrameFetchError(RuntimeError):
    """Raised when a remote reference frame URL cannot be safely downloaded."""


def sniff_image_mime(header: bytes) -> Optional[SupportedImageMime]:
    """Detect JPEG, PNG, or WebP from leading magic bytes."""
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    return None


def decode_base64_frame(
    raw_input: str,
    max_bytes: int,
    declared_mime: Optional[SupportedImageMime] = None,
) -> tuple[bytes, SupportedImageMime]:
    """Decode and verify a base64-encoded image, returning (raw_bytes, detected_mime)."""
    payload = raw_input.strip()
    data_uri_mime: Optional[str] = None

    match = _DATA_URI_RE.match(payload)
    if match:
        data_uri_mime = match.group("mime").lower()
        payload = match.group("data")

    # Strip whitespace inserted by mobile encoders/line-wrappers
    compact = "".join(payload.split())
    if not compact:
        raise FrameValidationError("reference_frame.base64_data is empty.")

    # Fast-reject oversized payloads before allocating decoded buffer
    estimated_bytes = (len(compact) * 3) // 4
    if estimated_bytes > max_bytes + 4:
        raise FrameValidationError(
            f"reference_frame exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB."
        )

    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise FrameValidationError("reference_frame.base64_data is not valid base64.") from exc

    if len(decoded) > max_bytes:
        raise FrameValidationError(
            f"reference_frame exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB."
        )

    detected_mime = sniff_image_mime(decoded[:16])
    if detected_mime is None:
        raise FrameValidationError(
            "Unsupported or corrupted image bytes. Supported formats: JPEG, PNG, WebP."
        )

    if data_uri_mime and data_uri_mime != detected_mime:
        raise FrameValidationError(
            f"Data URI MIME type ({data_uri_mime}) does not match image bytes ({detected_mime})."
        )

    if declared_mime and declared_mime != detected_mime:
        raise FrameValidationError(
            f"Declared mime_type ({declared_mime}) does not match image bytes ({detected_mime})."
        )

    return decoded, detected_mime


def validate_base64_frame(
    raw_input: str,
    max_bytes: int,
    declared_mime: Optional[SupportedImageMime] = None,
) -> tuple[int, SupportedImageMime]:
    """Validate base64 frame and return (decoded_byte_length, detected_mime_type)."""
    decoded, detected_mime = decode_base64_frame(
        raw_input=raw_input,
        max_bytes=max_bytes,
        declared_mime=declared_mime,
    )
    return len(decoded), detected_mime


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_reference_url(url_str: str, allow_http: bool = False) -> str:
    """Validate URL scheme and block obvious internal/SSRF targets."""
    parsed = urlparse(url_str)
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if parsed.scheme not in allowed_schemes:
        scheme_label = "http/https" if allow_http else "https"
        raise FrameValidationError(
            f"reference_frame.url must use {scheme_label}."
        )

    if parsed.username or parsed.password:
        raise FrameValidationError(
            "reference_frame.url must not contain embedded credentials."
        )

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise FrameValidationError("reference_frame.url is missing a valid hostname.")

    if host in _BLOCKED_HOSTNAMES or host.endswith(".localhost") or host.endswith(".local"):
        raise FrameValidationError(
            "reference_frame.url points to a disallowed internal host."
        )

    # Check literal IP addresses against private/loopback/link-local ranges
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return url_str

    if not _is_public_ip(ip):
        raise FrameValidationError(
            "reference_frame.url points to a disallowed non-public IP address."
        )

    return url_str


def _resolve_and_verify_public_host(url_str: str) -> None:
    """Ensure every DNS record for url_str resolves to a globally routable public IP."""
    parsed = urlparse(url_str)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ReferenceFrameFetchError("Could not resolve reference_frame.url host.") from exc

    if not addr_infos:
        raise ReferenceFrameFetchError("reference_frame.url host resolved to no addresses.")

    for info in addr_infos:
        ip_str = info[4][0]
        ip = ipaddress.ip_address(ip_str)
        if not _is_public_ip(ip):
            raise FrameValidationError(
                "reference_frame.url resolves to a disallowed non-public IP address."
            )


async def fetch_reference_frame_bytes(
    url_str: str,
    *,
    max_bytes: int,
    timeout_seconds: float,
    allow_http: bool = False,
    declared_mime: Optional[SupportedImageMime] = None,
) -> tuple[bytes, SupportedImageMime]:
    """Safely download a reference image URL with DNS/redirect SSRF checks and byte caps."""
    current_url = validate_reference_url(url_str, allow_http=allow_http)

    async with httpx.AsyncClient(
        follow_redirects=False,
        timeout=httpx.Timeout(timeout_seconds),
        headers={"Accept": "image/jpeg,image/png,image/webp"},
    ) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            await asyncio.to_thread(_resolve_and_verify_public_host, current_url)
            try:
                async with client.stream("GET", current_url) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            raise ReferenceFrameFetchError(
                                "Reference frame URL redirected without a Location header."
                            )
                        next_url = urljoin(current_url, location)
                        current_url = validate_reference_url(next_url, allow_http=allow_http)
                        continue

                    if response.status_code != 200:
                        raise ReferenceFrameFetchError(
                            f"Failed to fetch reference frame URL (HTTP {response.status_code})."
                        )

                    content_length = response.headers.get("content-length")
                    if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                        raise FrameValidationError(
                            f"reference_frame exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB."
                        )

                    buffer = bytearray()
                    async for chunk in response.aiter_bytes():
                        buffer.extend(chunk)
                        if len(buffer) > max_bytes:
                            raise FrameValidationError(
                                f"reference_frame exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB."
                            )

                    raw_bytes = bytes(buffer)
                    detected_mime = sniff_image_mime(raw_bytes[:16])
                    if detected_mime is None:
                        raise FrameValidationError(
                            "Downloaded reference frame is not a valid JPEG, PNG, or WebP image."
                        )
                    if declared_mime and declared_mime != detected_mime:
                        raise FrameValidationError(
                            f"Declared mime_type ({declared_mime}) does not match downloaded image ({detected_mime})."
                        )
                    return raw_bytes, detected_mime
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                raise ReferenceFrameFetchError(
                    "Timed out or failed while downloading reference_frame.url."
                ) from exc

    raise ReferenceFrameFetchError("Too many redirects while fetching reference_frame.url.")
