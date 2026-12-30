"""Last-frame extraction utility for scene-to-scene Frame Conditioning.

Prefers `ffmpeg` when installed (no shell invocation; temp files always cleaned).
Falls back cleanly during mock/dev runs or environments without `ffmpeg` so
chaining `last_frame.reference_frame` into the next shot always stays valid.
"""

import asyncio
import base64
import logging
import os
import shutil
import tempfile
from typing import Optional
from urllib.parse import urljoin

import httpx

from app.schemas.pipeline import ExtractedFrameInfo, ReferenceFrame
from app.utils.frame_utils import (
    FrameValidationError,
    ReferenceFrameFetchError,
    _resolve_and_verify_public_host,
    validate_reference_url,
)

logger = logging.getLogger("video_pipeline.frame_extractor")

# Valid minimal 1x1 PNG used only when neither ffmpeg nor a prior reference exists
_FALLBACK_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
)
_FALLBACK_PNG_DATA_URI = (
    f"data:image/png;base64,{base64.b64encode(_FALLBACK_PNG_BYTES).decode('ascii')}"
)

_MAX_REDIRECTS = 3


async def _download_video_bytes(
    url_str: str,
    *,
    max_bytes: int,
    timeout_seconds: float,
    allow_http: bool = False,
) -> bytes:
    """Download a completed video clip with DNS/redirect SSRF guards and byte cap."""
    current_url = validate_reference_url(url_str, allow_http=allow_http)

    async with httpx.AsyncClient(
        follow_redirects=False,
        timeout=httpx.Timeout(timeout_seconds),
    ) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            await asyncio.to_thread(_resolve_and_verify_public_host, current_url)
            try:
                async with client.stream("GET", current_url) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            raise ReferenceFrameFetchError(
                                "Video URL redirected without a Location header."
                            )
                        current_url = validate_reference_url(
                            urljoin(current_url, location), allow_http=allow_http
                        )
                        continue

                    if response.status_code != 200:
                        raise ReferenceFrameFetchError(
                            f"Failed to download video URL (HTTP {response.status_code})."
                        )

                    content_length = response.headers.get("content-length")
                    if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                        raise FrameValidationError("Completed video exceeds download size cap.")

                    buffer = bytearray()
                    async for chunk in response.aiter_bytes():
                        buffer.extend(chunk)
                        if len(buffer) > max_bytes:
                            raise FrameValidationError("Completed video exceeds download size cap.")
                    return bytes(buffer)
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                raise ReferenceFrameFetchError(
                    "Timed out or failed while downloading completed video."
                ) from exc

    raise ReferenceFrameFetchError("Too many redirects while downloading completed video.")


async def _run_ffmpeg_last_frame(
    ffmpeg_bin: str,
    video_path: str,
    seek_offset: str,
    timeout_seconds: float,
) -> bytes:
    """Invoke ffmpeg without a shell to grab a single JPEG frame near EOF."""
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-sseof",
        seek_offset,
        "-i",
        video_path,
        "-frames:v",
        "1",
        "-q:v",
        "2",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_seconds
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError("ffmpeg last-frame extraction timed out.")

    if proc.returncode != 0:
        err_msg = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg exited with code {proc.returncode}: {err_msg}")
    return stdout


def _fallback_frame(
    *,
    is_mock: bool,
    previous_reference: Optional[ReferenceFrame],
    note: str,
) -> ExtractedFrameInfo:
    """Return a valid ReferenceFrame fallback so scene chaining never crashes."""
    if previous_reference is not None:
        return ExtractedFrameInfo(
            mime_type=previous_reference.mime_type or "image/png",
            extraction_method="mock_fallback" if is_mock else "reused_reference_fallback",
            is_fallback=True,
            note=note,
            reference_frame=ReferenceFrame(
                url=previous_reference.url,
                base64_data=previous_reference.base64_data,
                mime_type=previous_reference.mime_type,
                frame_role="first_frame",
            ),
        )

    return ExtractedFrameInfo(
        mime_type="image/png",
        extraction_method="mock_fallback" if is_mock else "placeholder_fallback",
        is_fallback=True,
        note=note,
        reference_frame=ReferenceFrame(
            base64_data=_FALLBACK_PNG_DATA_URI,
            mime_type="image/png",
            frame_role="first_frame",
        ),
    )


async def extract_last_frame(
    *,
    video_bytes: Optional[bytes] = None,
    video_url: Optional[str] = None,
    previous_reference: Optional[ReferenceFrame] = None,
    is_mock: bool = False,
    max_video_bytes: int = 50 * 1024 * 1024,
    timeout_seconds: float = 20.0,
    allow_http: bool = False,
) -> ExtractedFrameInfo:
    """Extract the final frame of a generated video clip as a ReferenceFrame."""
    if is_mock:
        return _fallback_frame(
            is_mock=True,
            previous_reference=previous_reference,
            note="Mock render completed; returning fallback reference_frame for local scene chaining.",
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        logger.warning("ffmpeg not installed; using fallback last-frame extraction.")
        return _fallback_frame(
            is_mock=False,
            previous_reference=previous_reference,
            note="ffmpeg is not installed in this runtime; reused fallback frame for chaining.",
        )

    raw_video = video_bytes
    if raw_video is None and video_url:
        try:
            raw_video = await _download_video_bytes(
                video_url,
                max_bytes=max_video_bytes,
                timeout_seconds=timeout_seconds,
                allow_http=allow_http,
            )
        except (FrameValidationError, ReferenceFrameFetchError) as exc:
            logger.warning("Could not download video for frame extraction: %s", exc)
            return _fallback_frame(
                is_mock=False,
                previous_reference=previous_reference,
                note=f"Video download for frame extraction failed ({exc}); using fallback frame.",
            )

    if not raw_video:
        return _fallback_frame(
            is_mock=False,
            previous_reference=previous_reference,
            note="No video bytes available for frame extraction; using fallback frame.",
        )

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(raw_video)
            tmp_path = tmp.name

        frame_bytes = await _run_ffmpeg_last_frame(ffmpeg_bin, tmp_path, "-0.1", timeout_seconds)
        if not frame_bytes:
            # Very short videos can miss -0.1s seek; retry with wider window
            frame_bytes = await _run_ffmpeg_last_frame(ffmpeg_bin, tmp_path, "-1", timeout_seconds)

        if not frame_bytes:
            raise RuntimeError("ffmpeg produced empty JPEG output.")

        data_uri = f"data:image/jpeg;base64,{base64.b64encode(frame_bytes).decode('ascii')}"
        return ExtractedFrameInfo(
            mime_type="image/jpeg",
            extraction_method="ffmpeg",
            is_fallback=False,
            note="Extracted final frame via ffmpeg.",
            reference_frame=ReferenceFrame(
                base64_data=data_uri,
                mime_type="image/jpeg",
                frame_role="first_frame",
            ),
        )
    except Exception as exc:
        logger.warning("ffmpeg last-frame extraction failed: %s", exc)
        return _fallback_frame(
            is_mock=False,
            previous_reference=previous_reference,
            note=f"ffmpeg extraction failed ({exc}); using fallback frame.",
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
