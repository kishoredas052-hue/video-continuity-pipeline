"""Layer 4: Rendering Engine Connectors (Veo & Kling) and Async Job Manager.

Uses an adapter pattern so Layers 1–3 never couple to a single video provider.
Job submission is non-blocking: `POST /api/v1/scenes/generate` returns 202
immediately while background tasks poll providers and extract the last frame
for the next shot's `reference_frame`.
"""

from abc import ABC, abstractmethod
import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import time
from typing import Optional
import uuid

from google import genai
from google.genai import _interactions_errors as interactions_errors
from google.genai import errors as genai_errors
import httpx

from app.config import Settings
from app.schemas.pipeline import (
    ContinuityBrief,
    ReferenceFrame,
    RenderEngine,
    RenderJobReceipt,
    RouteDecision,
    SceneGenerationRequest,
)
from app.services.job_store import InMemoryJobStore
from app.utils.error_utils import extract_sdk_error_details, scrub_secrets
from app.utils.frame_utils import decode_base64_frame, fetch_reference_frame_bytes
from app.utils.video_frame_extractor import extract_last_frame

logger = logging.getLogger("video_pipeline.render_engine")

ProgressCallback = Callable[[int, Optional[str], Optional[str]], Awaitable[None]]


class RenderConfigurationError(RuntimeError):
    """Raised when a render engine API key is missing and fallback is disabled."""


class RenderProviderError(RuntimeError):
    """Raised when a downstream video rendering provider fails or times out."""


@dataclass
class RenderResult:
    """Normalized output returned by any Layer 4 provider connector."""

    provider_job_id: str
    video_url: Optional[str] = None
    video_bytes: Optional[bytes] = None
    is_mock: bool = False


def _is_gemini_file_uri(uri: str) -> bool:
    """Return True when uri points to a Google Gemini Files API asset."""
    return "files/" in uri and (
        "generativelanguage.googleapis.com" in uri or uri.startswith("files/")
    )


def _normalize_gemini_file_name(uri: str) -> str:
    """Extract canonical `files/<id>` resource name from a File API URI."""
    match = re.search(r"files/([a-zA-Z0-9_-]+)", uri)
    if match:
        return f"files/{match.group(1)}"
    return uri.rstrip("/").split("/")[-1]


async def _resolve_image_part(
    ref: Optional[ReferenceFrame],
    settings: Settings,
) -> Optional[tuple[str, str]]:
    """Return (base64_data, mime_type) for provider image-to-video APIs."""
    if ref is None:
        return None
    if ref.base64_data is not None:
        raw_bytes, mime_type = await asyncio.to_thread(
            decode_base64_frame,
            ref.base64_data,
            settings.max_reference_frame_bytes,
            ref.mime_type,
        )
        b64_data = await asyncio.to_thread(lambda: base64.b64encode(raw_bytes).decode("ascii"))
        return b64_data, mime_type
    if ref.url is not None:
        raw_bytes, mime_type = await fetch_reference_frame_bytes(
            url_str=str(ref.url),
            max_bytes=settings.max_reference_frame_bytes,
            timeout_seconds=settings.frame_fetch_timeout_seconds,
            allow_http=settings.allow_http_reference_urls,
            declared_mime=ref.mime_type,
        )
        b64_data = await asyncio.to_thread(lambda: base64.b64encode(raw_bytes).decode("ascii"))
        return b64_data, mime_type
    return None


class BaseRenderConnector(ABC):
    """Abstract connector implemented by each downstream video engine."""

    engine_name: RenderEngine

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when real provider credentials are present."""

    @abstractmethod
    async def render(
        self,
        *,
        job_id: str,
        request: SceneGenerationRequest,
        route: RouteDecision,
        brief: ContinuityBrief,
        on_progress: ProgressCallback,
    ) -> RenderResult:
        """Execute rendering (or mock simulation) and return the normalized result."""

    async def _run_mock(
        self,
        *,
        job_id: str,
        on_progress: ProgressCallback,
    ) -> RenderResult:
        """Simulate non-blocking provider progress transitions for local testing."""
        delay = self.settings.mock_render_delay_seconds
        provider_id = f"mock-{self.engine_name}-{job_id[:8]}"
        await on_progress(20, provider_id, f"Sending request to {self.engine_name} (mock)")
        if delay > 0:
            await asyncio.sleep(delay)
        await on_progress(40, provider_id, f"Waiting for {self.engine_name} operation (mock)")
        if delay > 0:
            await asyncio.sleep(delay)
        return RenderResult(
            provider_job_id=provider_id,
            video_url=f"https://mock-cdn.local/videos/{self.engine_name}/{job_id}.mp4",
            video_bytes=None,
            is_mock=True,
        )


class VeoConnector(BaseRenderConnector):
    """Google video generation adapter using `VEO_API_KEY` (or `GEMINI_API_KEY`).

    Uses the official `google-genai` Interactions API (`settings.veo_model`,
    default `gemini-omni-1.2-flash`) for image-to-video Frame Conditioning.
    """

    engine_name: RenderEngine = "veo"

    def __init__(
        self,
        settings: Settings,
        client: Optional[genai.Client] = None,
    ) -> None:
        super().__init__(settings)
        self._client = client
        self._owns_client = False

    @property
    def is_configured(self) -> bool:
        return self._client is not None or self.settings.is_veo_configured

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        api_key = self.settings.effective_veo_api_key
        if not api_key:
            raise RenderConfigurationError(
                "Neither VEO_API_KEY nor GEMINI_API_KEY is configured."
            )
        self._client = genai.Client(api_key=api_key)
        self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aio.aclose()
            self._client = None
            self._owns_client = False

    async def render(
        self,
        *,
        job_id: str,
        request: SceneGenerationRequest,
        route: RouteDecision,
        brief: ContinuityBrief,
        on_progress: ProgressCallback,
    ) -> RenderResult:
        if not self.is_configured:
            if self.settings.allow_render_mock_fallback:
                logger.warning("Veo key missing; running mock render for job_id=%s.", job_id)
                return await self._run_mock(job_id=job_id, on_progress=on_progress)
            raise RenderConfigurationError(
                "VEO_API_KEY (or GEMINI_API_KEY) must be configured in production."
            )

        prompt_text = brief.enhanced_prompt
        if brief.negative_prompt:
            prompt_text = f"{prompt_text}\nAvoid: {brief.negative_prompt}"

        # Offload base64 decode/encode so large frames don't block FastAPI's event loop
        image_part = await _resolve_image_part(request.reference_frame, self.settings)
        image_bytes_len = len(base64.b64decode(image_part[0])) if image_part is not None else 0
        content_parts: list[dict[str, str]] = []
        if image_part is not None:
            b64_data, mime_type = image_part
            content_parts.append({"type": "image", "data": b64_data, "mime_type": mime_type})
        content_parts.append({"type": "text", "text": prompt_text})

        response_format: dict[str, object] = {
            "type": "video",
            "delivery": "uri",
            "duration": f"{request.continuity_state.duration_seconds}s",
        }
        if request.continuity_state.aspect_ratio in ("16:9", "9:16"):
            response_format["aspect_ratio"] = request.continuity_state.aspect_ratio

        secret_values = (
            self.settings.effective_veo_api_key,
            self.settings.gemini_api_key.get_secret_value().strip()
            if self.settings.is_gemini_configured and self.settings.gemini_api_key
            else None,
        )

        timeout_s = float(self.settings.render_timeout_seconds)
        t_start = time.monotonic()
        deadline = t_start + timeout_s
        client = self._get_client()

        logger.info(
            "Veo API call START job_id=%s sdk=client.aio.interactions.create model=%s api_version=v1 response_format=%s has_image=%s image_bytes=%d timeout_s=%.0f",
            job_id,
            self.settings.veo_model,
            response_format,
            image_part is not None,
            image_bytes_len,
            timeout_s,
        )
        await on_progress(20, None, f"Sending request to Veo ({self.settings.veo_model})")

        # Heartbeat task updates UI with live elapsed seconds while the initial
        # Gemini Omni Flash video call runs (create() waits for server-side render).
        heartbeat_stop = asyncio.Event()
        heartbeat_interval = max(1.0, min(5.0, float(self.settings.render_poll_interval_seconds)))

        async def _heartbeat() -> None:
            while not heartbeat_stop.is_set():
                try:
                    await asyncio.wait_for(heartbeat_stop.wait(), timeout=heartbeat_interval)
                    return
                except TimeoutError:
                    elapsed = int(time.monotonic() - t_start)
                    pct = min(38, 20 + (elapsed // 10) * 2)
                    await on_progress(
                        pct,
                        None,
                        f"Waiting for Veo video generation ({elapsed}s elapsed)",
                    )

        heartbeat_task = asyncio.create_task(_heartbeat())
        try:
            interaction = await asyncio.wait_for(
                client.aio.interactions.create(
                    model=self.settings.veo_model,
                    input=content_parts,
                    response_format=response_format,
                    timeout=timeout_s,
                    automatic_continuation=False,
                ),
                timeout=timeout_s,
            )
        except (interactions_errors.APIError, genai_errors.APIError) as exc:
            status_code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
            logger.error(
                "Veo API call FAILED job_id=%s elapsed_s=%.2f status=%s detail=%s",
                job_id,
                time.monotonic() - t_start,
                status_code,
                msg,
            )
            label = f"HTTP {status_code}" if status_code is not None else "API error"
            raise RenderProviderError(f"Veo generation failed ({label}): {msg}") from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            logger.error(
                "Veo API call TIMEOUT job_id=%s elapsed_s=%.2f timeout_s=%.0f",
                job_id,
                time.monotonic() - t_start,
                timeout_s,
            )
            raise RenderProviderError(
                f"Veo generation request timed out after {int(timeout_s)}s."
            ) from exc
        except httpx.HTTPError as exc:
            _code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
            logger.error(
                "Veo API call TRANSPORT_ERROR job_id=%s elapsed_s=%.2f detail=%s",
                job_id,
                time.monotonic() - t_start,
                msg,
            )
            raise RenderProviderError(f"Veo transport error: {msg}") from exc
        finally:
            heartbeat_stop.set()
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)

        provider_id = getattr(interaction, "id", None) or f"veo-{job_id}"
        inter_status = getattr(interaction, "status", "completed")
        out_vid_preview = getattr(interaction, "output_video", None)
        logger.info(
            "Veo API call RETURNED job_id=%s interaction_id=%s status=%s elapsed_s=%.2f has_uri=%s has_inline_data=%s",
            job_id,
            provider_id,
            inter_status,
            time.monotonic() - t_start,
            bool(getattr(out_vid_preview, "uri", None)) if out_vid_preview else False,
            bool(getattr(out_vid_preview, "data", None)) if out_vid_preview else False,
        )
        await on_progress(
            40,
            provider_id,
            f"Waiting for Veo operation ({int(time.monotonic() - t_start)}s elapsed)",
        )

        # If provider returned async in-progress state, poll until completion/failure
        poll_attempt = 0
        while getattr(interaction, "status", "completed") in ("queued", "in_progress", "processing"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RenderProviderError(
                    f"Veo render polling timed out after {int(timeout_s)}s."
                )
            await asyncio.sleep(min(self.settings.render_poll_interval_seconds, remaining))
            remaining = max(1.0, deadline - time.monotonic())
            try:
                interaction = await asyncio.wait_for(
                    client.aio.interactions.get(provider_id),
                    timeout=remaining,
                )
            except (interactions_errors.APIError, genai_errors.APIError) as exc:
                status_code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
                label = f"HTTP {status_code}" if status_code is not None else "API error"
                raise RenderProviderError(f"Veo polling failed ({label}): {msg}") from exc
            except (httpx.TimeoutException, TimeoutError) as exc:
                raise RenderProviderError(
                    f"Veo polling request timed out after {int(timeout_s)}s."
                ) from exc
            except httpx.HTTPError as exc:
                _code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
                raise RenderProviderError(f"Veo polling transport error: {msg}") from exc
            poll_attempt += 1
            elapsed = int(time.monotonic() - t_start)
            await on_progress(
                min(75, 40 + poll_attempt * 5),
                provider_id,
                f"Waiting for Veo operation ({elapsed}s elapsed)",
            )

        if getattr(interaction, "status", "completed") in ("failed", "cancelled"):
            err_detail = getattr(interaction, "errors", None) or getattr(interaction, "error", None)
            extra = f": {scrub_secrets(str(err_detail), secret_values)}" if err_detail else ""
            raise RenderProviderError(
                f"Veo render ended with status '{interaction.status}'{extra}."
            )

        output_video = getattr(interaction, "output_video", None)
        video_uri = getattr(output_video, "uri", None) if output_video else None
        video_b64 = getattr(output_video, "data", None) if output_video else None
        video_bytes = base64.b64decode(video_b64) if video_b64 else None

        # If delivery="uri" returned a Gemini Files API URI, wait until ACTIVE and download
        # bytes so the mobile <video> element can play /media/{job_id}.mp4 without auth headers.
        if video_uri and not video_bytes and _is_gemini_file_uri(video_uri):
            file_name = _normalize_gemini_file_name(video_uri)
            await on_progress(
                75,
                provider_id,
                f"Finalizing Veo video file ({int(time.monotonic() - t_start)}s elapsed)",
            )
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RenderProviderError(
                        f"Timed out waiting for Veo file '{file_name}' to become ACTIVE."
                    )
                f_info = await asyncio.wait_for(
                    asyncio.to_thread(client.files.get, name=file_name),
                    timeout=max(5.0, min(30.0, remaining)),
                )
                state_obj = getattr(f_info, "state", None)
                state_name = (
                    getattr(state_obj, "name", str(state_obj)).upper()
                    if state_obj is not None
                    else "ACTIVE"
                )
                if state_name == "ACTIVE":
                    break
                if state_name == "FAILED":
                    raise RenderProviderError(f"Veo file '{file_name}' entered FAILED state.")
                await asyncio.sleep(min(self.settings.render_poll_interval_seconds, max(1.0, remaining)))

            remaining = max(10.0, deadline - time.monotonic())
            downloaded = await asyncio.wait_for(
                asyncio.to_thread(client.files.download, file=video_uri),
                timeout=remaining,
            )
            if not downloaded:
                raise RenderProviderError("Veo file download returned empty bytes.")
            video_bytes = bytes(downloaded)
            video_uri = None  # Serve via local /media/{job_id}.mp4

        if not video_uri and not video_bytes:
            raise RenderProviderError("Veo completed without returning video data or URI.")

        return RenderResult(
            provider_job_id=provider_id,
            video_url=video_uri,
            video_bytes=video_bytes,
            is_mock=False,
        )


class KlingConnector(BaseRenderConnector):
    """Kling REST API adapter using `KLING_API_KEY`."""

    engine_name: RenderEngine = "kling"

    def __init__(
        self,
        settings: Settings,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        super().__init__(settings)
        self._http_client = http_client

    @property
    def is_configured(self) -> bool:
        return self.settings.is_kling_configured

    async def render(
        self,
        *,
        job_id: str,
        request: SceneGenerationRequest,
        route: RouteDecision,
        brief: ContinuityBrief,
        on_progress: ProgressCallback,
    ) -> RenderResult:
        if not self.is_configured:
            if self.settings.allow_render_mock_fallback:
                logger.warning("KLING_API_KEY missing; running mock render for job_id=%s.", job_id)
                return await self._run_mock(job_id=job_id, on_progress=on_progress)
            raise RenderConfigurationError("KLING_API_KEY must be configured in production.")

        api_key = self.settings.kling_api_key.get_secret_value().strip()
        base_url = self.settings.kling_api_base_url.rstrip("/")
        is_image_to_video = request.reference_frame is not None
        endpoint = (
            f"{base_url}/v1/videos/image2video"
            if is_image_to_video
            else f"{base_url}/v1/videos/text2video"
        )

        payload: dict[str, object] = {
            "model_name": self.settings.kling_model,
            "prompt": brief.enhanced_prompt,
            "negative_prompt": brief.negative_prompt,
            "duration": str(request.continuity_state.duration_seconds),
            "aspect_ratio": request.continuity_state.aspect_ratio,
        }
        if is_image_to_video and request.reference_frame is not None:
            ref = request.reference_frame
            if ref.url is not None:
                payload["image"] = str(ref.url)
            elif ref.base64_data is not None:
                # Kling accepts raw base64 without data URI header
                raw_bytes, _mime = decode_base64_frame(
                    raw_input=ref.base64_data,
                    max_bytes=self.settings.max_reference_frame_bytes,
                    declared_mime=ref.mime_type,
                )
                payload["image"] = base64.b64encode(raw_bytes).decode("ascii")
            payload["cfg_scale"] = round(max(0.0, min(1.0, request.conditioning_strength)), 2)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.render_timeout_seconds)
        )
        try:
            await on_progress(20, None, "Sending request to Kling")
            try:
                submit_resp = await client.post(endpoint, json=payload, headers=headers)
            except httpx.RequestError as exc:
                raise RenderProviderError("Failed to reach Kling API.") from exc

            if submit_resp.status_code >= 400:
                raise RenderProviderError(
                    f"Kling submission rejected (HTTP {submit_resp.status_code})."
                )

            submit_data = submit_resp.json()
            task_id = (submit_data.get("data") or {}).get("task_id")
            if not task_id:
                raise RenderProviderError("Kling API response missing data.task_id.")

            await on_progress(40, str(task_id), "Waiting for Kling operation")

            poll_url = f"{endpoint}/{task_id}"
            deadline = time.monotonic() + self.settings.render_timeout_seconds
            while True:
                if time.monotonic() >= deadline:
                    raise RenderProviderError("Kling render polling timed out.")

                poll_resp = await client.get(poll_url, headers=headers)
                if poll_resp.status_code >= 400:
                    raise RenderProviderError(
                        f"Kling polling failed (HTTP {poll_resp.status_code})."
                    )

                task_data = (poll_resp.json().get("data")) or {}
                task_status = str(task_data.get("task_status", "")).lower()

                if task_status == "succeed":
                    videos = ((task_data.get("task_result") or {}).get("videos")) or []
                    video_url = videos[0].get("url") if videos else None
                    if not video_url:
                        raise RenderProviderError("Kling succeeded without returning a video URL.")
                    return RenderResult(
                        provider_job_id=str(task_id),
                        video_url=video_url,
                        video_bytes=None,
                        is_mock=False,
                    )

                if task_status == "failed":
                    msg = task_data.get("task_status_msg") or "Unknown Kling failure."
                    raise RenderProviderError(f"Kling render failed: {msg}")

                await on_progress(65, str(task_id), "Waiting for Kling operation")
                await asyncio.sleep(self.settings.render_poll_interval_seconds)
        finally:
            if owns_client:
                await client.aclose()


class RenderEngineRegistry:
    """Registry mapping engine names to their connector adapters."""

    def __init__(self, settings: Settings) -> None:
        self._connectors: dict[RenderEngine, BaseRenderConnector] = {
            "veo": VeoConnector(settings),
            "kling": KlingConnector(settings),
        }

    def register(self, engine: RenderEngine, connector: BaseRenderConnector) -> None:
        self._connectors[engine] = connector

    def get(self, engine: RenderEngine) -> BaseRenderConnector:
        if engine not in self._connectors:
            raise ValueError(f"Unsupported render engine: {engine}")
        return self._connectors[engine]

    async def aclose(self) -> None:
        for connector in self._connectors.values():
            if hasattr(connector, "aclose"):
                await connector.aclose()


class RenderManager:
    """Coordinates non-blocking job submission, background polling, and frame extraction."""

    def __init__(
        self,
        *,
        settings: Settings,
        job_store: InMemoryJobStore,
        registry: Optional[RenderEngineRegistry] = None,
    ) -> None:
        self.settings = settings
        self.job_store = job_store
        self.registry = registry or RenderEngineRegistry(settings)
        self._tasks: set[asyncio.Task] = set()

    async def submit_job(
        self,
        request: SceneGenerationRequest,
        route: RouteDecision,
        brief: ContinuityBrief,
    ) -> RenderJobReceipt:
        """Create a queued job record immediately and kick off background rendering."""
        connector = self.registry.get(brief.recommended_engine)
        if not connector.is_configured and not self.settings.allow_render_mock_fallback:
            raise RenderConfigurationError(
                f"Engine '{brief.recommended_engine}' is not configured in production."
            )

        job_id = f"job_{uuid.uuid4().hex[:16]}"
        is_mock = not connector.is_configured

        await self.job_store.create(
            job_id=job_id,
            session_id=request.continuity_state.session_id,
            scene_index=request.continuity_state.scene_index,
            engine=brief.recommended_engine,
            continuity_brief=brief,
            is_mock=is_mock,
        )

        task = asyncio.create_task(
            self._run_job(job_id=job_id, connector=connector, request=request, route=route, brief=brief)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        return RenderJobReceipt(
            job_id=job_id,
            engine=brief.recommended_engine,
            status="queued",
            status_url=f"/jobs/{job_id}",
            is_mock=is_mock,
            is_placeholder=is_mock,
        )

    def _persist_local_video(self, job_id: str, video_bytes: bytes) -> str:
        """Persist raw video bytes locally and return a relative media URL."""
        media_dir = Path(self.settings.media_storage_dir)
        media_dir.mkdir(parents=True, exist_ok=True)
        out_path = media_dir / f"{job_id}.mp4"
        out_path.write_bytes(video_bytes)
        return f"/media/{job_id}.mp4"

    async def _run_job(
        self,
        *,
        job_id: str,
        connector: BaseRenderConnector,
        request: SceneGenerationRequest,
        route: RouteDecision,
        brief: ContinuityBrief,
    ) -> None:
        async def on_progress(
            pct: int,
            provider_id: Optional[str] = None,
            message: Optional[str] = None,
        ) -> None:
            await self.job_store.update(
                job_id,
                status="processing",
                progress=pct,
                message=message,
                provider_job_id=provider_id,
            )

        timeout_s = float(self.settings.render_timeout_seconds)
        try:
            await self.job_store.update(
                job_id,
                status="processing",
                progress=10,
                message=f"Starting {connector.engine_name} render worker",
            )
            result = await asyncio.wait_for(
                connector.render(
                    job_id=job_id,
                    request=request,
                    route=route,
                    brief=brief,
                    on_progress=on_progress,
                ),
                timeout=timeout_s,
            )

            await self.job_store.update(
                job_id,
                status="processing",
                progress=80,
                message="Downloading/extracting frame",
                provider_job_id=result.provider_job_id,
            )

            video_url = result.video_url
            if result.video_bytes and not video_url:
                video_url = await asyncio.to_thread(
                    self._persist_local_video, job_id, result.video_bytes
                )

            last_frame = await asyncio.wait_for(
                extract_last_frame(
                    video_bytes=result.video_bytes,
                    video_url=None if result.is_mock else result.video_url,
                    previous_reference=request.reference_frame,
                    is_mock=result.is_mock,
                    max_video_bytes=self.settings.max_video_download_bytes,
                    timeout_seconds=self.settings.frame_fetch_timeout_seconds,
                    allow_http=self.settings.allow_http_reference_urls,
                ),
                timeout=max(20.0, float(self.settings.frame_fetch_timeout_seconds) + 10.0),
            )

            await self.job_store.update(
                job_id,
                status="completed",
                progress=100,
                message="Completed",
                video_url=video_url,
                last_frame=last_frame,
                provider_job_id=result.provider_job_id,
                is_mock=result.is_mock,
            )
            logger.info(
                "Render job completed job_id=%s engine=%s mock=%s frame_method=%s",
                job_id,
                connector.engine_name,
                result.is_mock,
                last_frame.extraction_method,
            )
        except asyncio.CancelledError:
            await self.job_store.update(
                job_id,
                status="failed",
                message="Cancelled",
                error="Render job was cancelled during server shutdown.",
            )
            raise
        except TimeoutError as exc:
            error_text = f"TimeoutError: Render job timed out after {int(timeout_s)}s."
            logger.exception(
                "Render job timed out job_id=%s engine=%s timeout_s=%.0f",
                job_id,
                connector.engine_name,
                timeout_s,
            )
            await self.job_store.update(
                job_id,
                status="failed",
                message="Timed out",
                error=error_text,
            )
        except Exception as exc:
            secrets = (
                self.settings.effective_veo_api_key,
                self.settings.gemini_api_key.get_secret_value().strip()
                if self.settings.is_gemini_configured and self.settings.gemini_api_key
                else None,
                self.settings.kling_api_key.get_secret_value().strip()
                if self.settings.is_kling_configured and self.settings.kling_api_key
                else None,
            )
            safe_msg = scrub_secrets(str(exc), secrets) or type(exc).__name__
            error_text = f"{type(exc).__name__}: {safe_msg}"
            logger.exception(
                "Render job failed job_id=%s engine=%s error=%s",
                job_id,
                connector.engine_name,
                error_text,
            )
            await self.job_store.update(
                job_id,
                status="failed",
                message="Failed",
                error=error_text,
            )

    async def shutdown(self) -> None:
        """Cancel any active background jobs and close provider clients."""
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.registry.aclose()
