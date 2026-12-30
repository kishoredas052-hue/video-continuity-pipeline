"""Layer 3: Gemini Orchestrator (Decision & Continuity Logic).

Uses the official `google-genai` Interactions API (`client.aio.interactions.create`)
to perform multimodal Frame Conditioning analysis: combining the current scene
prompt, the previous shot's reference frame (base64 or safely fetched URL), and
the persistent `continuity_state` into a structured continuity brief tailored for
Veo / Kling.
"""

import asyncio
import base64
from datetime import datetime, timezone
import json
import logging
import time
from typing import Optional

from google import genai
from google.genai import _interactions_errors as interactions_errors
from google.genai import errors as genai_errors
import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.schemas.pipeline import (
    CameraState,
    ContinuityBrief,
    ContinuityState,
    RenderEngine,
    RouteDecision,
    SceneGenerationRequest,
    SupportedImageMime,
)
from app.utils.error_utils import extract_sdk_error_details
from app.utils.frame_utils import (
    decode_base64_frame,
    fetch_reference_frame_bytes,
)

logger = logging.getLogger("video_pipeline.orchestrator")

_SYSTEM_INSTRUCTION = """You are a senior cinematography continuity supervisor for a frame-conditioned AI video generation pipeline (targeting Veo and Kling).

Your task:
1. Carefully inspect the reference frame image (when provided) alongside the current continuity_state and incoming scene_prompt.
2. Detect every continuity cue visible in the reference frame: subject face/hair/build/wardrobe, held or foreground props, environment architecture/layout, lighting direction/hardness/color temperature, dominant color palette, and camera framing/angle/lens feel.
3. Produce an `enhanced_prompt` written as a crisp, cohesive, cinematic video-generation prompt that starts seamlessly from the reference frame and executes the new action in `scene_prompt` without breaking visual continuity.
4. Return `negative_prompt` listing concrete visual mismatches to prevent (e.g. wardrobe changes, extra/missing props, shifted light direction, flipped screen direction, sudden lens warp, altered background layout).
5. Return `consistency_notes` summarizing any visual drift risks you detected (between the prompt, continuity_state, and reference frame) and exactly how your prompt fixes them.
6. Return updated lock fields reflecting the continuity state that should carry forward into the *next* scene after this clip finishes.
7. Keep `recommended_engine` as `"veo"` or `"kling"` based on the shot requirements (unless overridden by the caller).

Rules:
- Treat the reference frame as visual ground truth when it conflicts with vague prompt text.
- Preserve existing non-empty locks unless the scene_prompt explicitly calls for a change (e.g., removing a jacket or entering a new room).
- Never invent dialogue, subtitles, or watermarks.
- Keep notes concise and actionable for mobile client display."""


class GeminiOrchestratorError(RuntimeError):
    """Base error for Layer 3 orchestration failures."""


class GeminiConfigurationError(GeminiOrchestratorError):
    """Raised when GEMINI_API_KEY is missing in an environment that disallows fallback."""


class GeminiRateLimitError(GeminiOrchestratorError):
    """Raised when Gemini API returns HTTP 429 / quota exhaustion."""


class GeminiUpstreamError(GeminiOrchestratorError):
    """Raised when Gemini API returns an error, times out, or produces invalid output."""


# Clean, flat JSON schema without $defs / minLength / maxLength / maxItems keywords
# that can cause HTTP 400 INVALID_ARGUMENT on strict structured-output validators.
_GEMINI_RESPONSE_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "enhanced_prompt": {"type": "string"},
        "negative_prompt": {"type": "string"},
        "consistency_notes": {"type": "array", "items": {"type": "string"}},
        "recommended_engine": {"type": "string", "enum": ["veo", "kling"]},
        "updated_subject_locks": {"type": "array", "items": {"type": "string"}},
        "updated_props_locks": {"type": "array", "items": {"type": "string"}},
        "updated_environment_lock": {"type": ["string", "null"]},
        "updated_lighting_profile": {"type": ["string", "null"]},
        "updated_color_palette": {"type": "array", "items": {"type": "string"}},
        "updated_camera_state": {
            "type": ["object", "null"],
            "properties": {
                "shot_type": {"type": ["string", "null"]},
                "angle": {"type": ["string", "null"]},
                "movement": {"type": ["string", "null"]},
                "lens_mm": {"type": ["integer", "null"]},
            },
        },
    },
    "required": ["enhanced_prompt", "negative_prompt", "recommended_engine"],
}


class _CameraStateOutput(BaseModel):
    shot_type: Optional[str] = Field(default=None)
    angle: Optional[str] = Field(default=None)
    movement: Optional[str] = Field(default=None)
    lens_mm: Optional[int] = Field(default=None, ge=12, le=200)


class _GeminiContinuityPayload(BaseModel):
    """Validated continuity payload parsed from Gemini's JSON response.

    Server-owned fields (session_id, scene_index, aspect_ratio, duration_seconds,
    seed, previous_job_id) are intentionally excluded so the LLM cannot mutate them.
    """

    enhanced_prompt: str = Field(min_length=10, max_length=3000)
    negative_prompt: str = Field(min_length=3, max_length=1500)
    consistency_notes: list[str] = Field(default_factory=list, max_length=10)
    recommended_engine: RenderEngine
    updated_subject_locks: list[str] = Field(default_factory=list, max_length=20)
    updated_props_locks: list[str] = Field(default_factory=list, max_length=20)
    updated_environment_lock: Optional[str] = Field(default=None, max_length=500)
    updated_lighting_profile: Optional[str] = Field(default=None, max_length=300)
    updated_color_palette: list[str] = Field(default_factory=list, max_length=10)
    updated_camera_state: Optional[_CameraStateOutput] = None


class GeminiOrchestrator:
    """Decision & Continuity logic layer powered by the Gemini Interactions API."""

    def __init__(
        self,
        settings: Settings,
        client: Optional[genai.Client] = None,
    ) -> None:
        self.settings = settings
        self._client = client
        self._owns_client = False

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        if not self.settings.is_gemini_configured:
            raise GeminiConfigurationError("GEMINI_API_KEY is not configured.")
        api_key = self.settings.gemini_api_key.get_secret_value().strip()
        self._client = genai.Client(api_key=api_key)
        self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Close the underlying async SDK HTTP client if owned by this orchestrator."""
        if self._client is not None and self._owns_client:
            await self._client.aio.aclose()
            self._client = None
            self._owns_client = False

    async def _resolve_reference_image(
        self,
        request: SceneGenerationRequest,
    ) -> Optional[tuple[int, str, SupportedImageMime]]:
        """Return (raw_byte_size, base64_str, mime_type) for the reference frame."""
        ref = request.reference_frame
        if ref is None:
            return None

        if ref.base64_data is not None:
            raw_bytes, mime_type = await asyncio.to_thread(
                decode_base64_frame,
                ref.base64_data,
                self.settings.max_reference_frame_bytes,
                ref.mime_type,
            )
            b64_str = await asyncio.to_thread(
                lambda: base64.b64encode(raw_bytes).decode("ascii")
            )
            return len(raw_bytes), b64_str, mime_type

        if ref.url is not None:
            raw_bytes, mime_type = await fetch_reference_frame_bytes(
                url_str=str(ref.url),
                max_bytes=self.settings.max_reference_frame_bytes,
                timeout_seconds=self.settings.frame_fetch_timeout_seconds,
                allow_http=self.settings.allow_http_reference_urls,
                declared_mime=ref.mime_type,
            )
            b64_str = await asyncio.to_thread(
                lambda: base64.b64encode(raw_bytes).decode("ascii")
            )
            return len(raw_bytes), b64_str, mime_type

        return None

    @staticmethod
    def _resolve_thinking_level(model: str, configured: Optional[str]) -> Optional[str]:
        """Map configured thinking level safely for the target Gemini model."""
        if not configured:
            return None
        level = configured.strip().lower()
        if not level:
            return None
        # Gemini 4 and Gemini 3.8 Flash do not support 'minimal'; fall back to 'low'.
        if level == "minimal" and (
            model.startswith("gemini-4") or model.startswith("gemini-3.8-flash")
        ):
            return "low"
        return level

    def _build_text_prompt(
        self,
        request: SceneGenerationRequest,
        route: RouteDecision,
        has_image: bool,
    ) -> str:
        state = request.continuity_state
        context = {
            "scene_prompt": request.scene_prompt,
            "preferred_engine": request.preferred_engine,
            "layer_2_route_hint": route.selected_engine,
            "conditioning_mode": route.conditioning_mode,
            "conditioning_strength": request.conditioning_strength,
            "has_reference_frame": has_image,
            "reference_frame_role": (
                request.reference_frame.frame_role if request.reference_frame else None
            ),
            "layer_2_warnings": route.warnings,
            "continuity_state": {
                "scene_index": state.scene_index,
                "subject_locks": state.subject_locks,
                "props_locks": state.props_locks,
                "environment_lock": state.environment_lock,
                "lighting_profile": state.lighting_profile,
                "color_palette": state.color_palette,
                "camera_state": (
                    state.camera_state.model_dump(exclude_none=True)
                    if state.camera_state
                    else None
                ),
                "aspect_ratio": state.aspect_ratio,
                "duration_seconds": state.duration_seconds,
            },
        }
        return (
            "Analyze the scene context"
            + (" and the attached reference frame image" if has_image else "")
            + " to produce the Frame Conditioning brief for the next video clip.\n\n"
            + json.dumps(context, indent=2)
        )

    def _merge_continuity_state(
        self,
        original: ContinuityState,
        gemini_output: _GeminiContinuityPayload,
        interaction_id: Optional[str],
    ) -> ContinuityState:
        """Deterministically merge Gemini updates while protecting server-owned fields."""
        merged_camera: Optional[CameraState] = original.camera_state
        if gemini_output.updated_camera_state is not None:
            merged_camera = CameraState(
                shot_type=gemini_output.updated_camera_state.shot_type,
                angle=gemini_output.updated_camera_state.angle,
                movement=gemini_output.updated_camera_state.movement,
                lens_mm=gemini_output.updated_camera_state.lens_mm,
            )

        return original.model_copy(
            update={
                "subject_locks": gemini_output.updated_subject_locks or original.subject_locks,
                "props_locks": gemini_output.updated_props_locks or original.props_locks,
                "environment_lock": (
                    gemini_output.updated_environment_lock or original.environment_lock
                ),
                "lighting_profile": (
                    gemini_output.updated_lighting_profile or original.lighting_profile
                ),
                "color_palette": gemini_output.updated_color_palette or original.color_palette,
                "camera_state": merged_camera,
                "previous_interaction_id": interaction_id or original.previous_interaction_id,
            }
        )

    def _build_fallback_brief(
        self,
        request: SceneGenerationRequest,
        route: RouteDecision,
    ) -> ContinuityBrief:
        """Deterministic local-testing fallback when GEMINI_API_KEY is not configured."""
        state = request.continuity_state
        prompt_parts = [request.scene_prompt]

        if state.subject_locks:
            prompt_parts.append(f"Subjects: {', '.join(state.subject_locks)}.")
        if state.props_locks:
            prompt_parts.append(f"Props: {', '.join(state.props_locks)}.")
        if state.environment_lock:
            prompt_parts.append(f"Environment: {state.environment_lock}.")
        if state.lighting_profile:
            prompt_parts.append(f"Lighting: {state.lighting_profile}.")
        if state.camera_state:
            cam_bits = [
                state.camera_state.shot_type,
                state.camera_state.angle,
                state.camera_state.movement,
                f"{state.camera_state.lens_mm}mm" if state.camera_state.lens_mm else None,
            ]
            cam_desc = ", ".join(bit for bit in cam_bits if bit)
            if cam_desc:
                prompt_parts.append(f"Camera: {cam_desc}.")

        notes = [
            "Fallback mode active: GEMINI_API_KEY is not set; visual reference frame was not analyzed by Gemini.",
            "Enhanced prompt was assembled deterministically from existing continuity_state locks.",
        ]
        notes.extend(route.warnings)

        return ContinuityBrief(
            enhanced_prompt=" ".join(prompt_parts),
            updated_continuity_state=state.model_copy(deep=True),
            consistency_notes=notes,
            negative_prompt=(
                "wardrobe change, altered face or hairstyle, missing props, "
                "sudden lighting shift, background geometry jump, flicker, watermark"
            ),
            recommended_engine=route.selected_engine,
            updated_interaction_id=state.previous_interaction_id,
            analysis_mode="fallback_no_api_key",
            model_used=None,
            used_fallback=True,
            is_placeholder=True,
        )

    async def build_continuity_brief(
        self,
        request: SceneGenerationRequest,
        route: RouteDecision,
    ) -> ContinuityBrief:
        """Analyze prompt, reference frame, and continuity_state via Gemini API."""
        # Allow clean local testing without GEMINI_API_KEY (disabled by default in production)
        if not self.settings.is_gemini_configured and self._client is None:
            if self.settings.allow_missing_key_fallback:
                logger.warning(
                    "GEMINI_API_KEY missing; returning deterministic local fallback brief."
                )
                return self._build_fallback_brief(request, route)
            raise GeminiConfigurationError(
                "GEMINI_API_KEY must be configured in production."
            )

        # Fetch/decode reference frame safely (SSRF DNS/redirect guards + magic bytes)
        resolved_image = await self._resolve_reference_image(request)
        text_prompt = self._build_text_prompt(
            request=request,
            route=route,
            has_image=resolved_image is not None,
        )

        image_bytes = 0
        content_parts: list[dict[str, str]] = [{"type": "text", "text": text_prompt}]
        if resolved_image is not None:
            image_bytes, b64_data, mime_type = resolved_image
            content_parts.append(
                {
                    "type": "image",
                    "data": b64_data,
                    "mime_type": mime_type,
                    "resolution": "medium",
                }
            )

        timeout_s = float(self.settings.gemini_timeout_seconds)
        thinking_level = self._resolve_thinking_level(
            self.settings.gemini_model,
            self.settings.gemini_thinking_level,
        )
        call_kwargs: dict[str, object] = {
            "model": self.settings.gemini_model,
            "system_instruction": _SYSTEM_INSTRUCTION,
            "input": content_parts,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": _GEMINI_RESPONSE_JSON_SCHEMA,
            },
            "timeout": timeout_s,
            "automatic_continuation": False,
        }
        if thinking_level:
            call_kwargs["generation_config"] = {"thinking_level": thinking_level}
        if request.continuity_state.previous_interaction_id:
            call_kwargs["previous_interaction_id"] = (
                request.continuity_state.previous_interaction_id
            )

        secret_values = (
            self.settings.gemini_api_key.get_secret_value().strip()
            if self.settings.is_gemini_configured and self.settings.gemini_api_key
            else None,
        )

        start_utc = datetime.now(timezone.utc).isoformat()
        t_start = time.monotonic()
        outcome = "error"
        logger.info(
            "Gemini request start=%s model=%s thinking_level=%s image_bytes=%d timeout_s=%.0f",
            start_utc,
            self.settings.gemini_model,
            thinking_level or "default",
            image_bytes,
            timeout_s,
        )

        client = self._get_client()
        try:
            interaction = await asyncio.wait_for(
                client.aio.interactions.create(**call_kwargs),
                timeout=timeout_s,
            )
            outcome = "ok"
        except interactions_errors.RateLimitError as exc:
            outcome = "rate_limited"
            _code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
            logger.warning("Gemini Interactions rate limit hit (429): %s", msg)
            raise GeminiRateLimitError(
                f"Gemini API rate limit exceeded: {msg}"
            ) from exc
        except interactions_errors.APITimeoutError as exc:
            outcome = "timeout"
            logger.error("Gemini Interactions API timed out after %.0fs.", timeout_s)
            raise GeminiUpstreamError(
                f"Gemini API request timed out after {int(timeout_s)}s while analyzing continuity."
            ) from exc
        except interactions_errors.APIConnectionError as exc:
            _code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
            logger.error("Gemini Interactions connection error: %s", msg)
            raise GeminiUpstreamError(
                f"Could not connect to Gemini API: {msg}"
            ) from exc
        except (interactions_errors.APIError, genai_errors.APIError) as exc:
            status_code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
            if status_code == 429:
                outcome = "rate_limited"
                logger.warning("Gemini API rate limit hit (429): %s", msg)
                raise GeminiRateLimitError(
                    f"Gemini API rate limit exceeded: {msg}"
                ) from exc
            if status_code in (401, 403):
                logger.error("Gemini API auth/permission error (status=%s): %s", status_code, msg)
                raise GeminiUpstreamError(
                    f"Gemini API authentication/permission error (HTTP {status_code}). "
                    "Verify GEMINI_API_KEY and API access in Render."
                ) from exc
            logger.error("Gemini API error (status=%s): %s", status_code, msg)
            code_label = f"HTTP {status_code}" if status_code is not None else "API error"
            raise GeminiUpstreamError(f"Gemini API failed ({code_label}): {msg}") from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            outcome = "timeout"
            logger.error("Gemini API request timed out after %.0fs.", timeout_s)
            raise GeminiUpstreamError(
                f"Gemini API request timed out after {int(timeout_s)}s while analyzing continuity."
            ) from exc
        except httpx.HTTPError as exc:
            _code, msg = extract_sdk_error_details(exc, extra_secrets=secret_values)
            logger.error("Gemini HTTP transport error: %s", msg)
            raise GeminiUpstreamError(f"Gemini API transport error: {msg}") from exc
        finally:
            elapsed_s = time.monotonic() - t_start
            logger.info(
                "Gemini request finished outcome=%s model=%s image_bytes=%d elapsed_s=%.2f",
                outcome,
                self.settings.gemini_model,
                image_bytes,
                elapsed_s,
            )

        raw_text = getattr(interaction, "output_text", None)
        if not raw_text:
            raise GeminiUpstreamError("Gemini API returned an empty continuity response.")

        try:
            parsed = _GeminiContinuityPayload.model_validate_json(raw_text)
        except ValidationError as exc:
            logger.error("Gemini structured output failed schema validation: %s", exc.error_count())
            raise GeminiUpstreamError(
                "Gemini returned output that did not match the continuity schema."
            ) from exc

        interaction_id = getattr(interaction, "id", None)
        updated_state = self._merge_continuity_state(
            original=request.continuity_state,
            gemini_output=parsed,
            interaction_id=interaction_id,
        )

        # Honor explicit caller engine selection over model recommendation
        selected_engine: RenderEngine = (
            request.preferred_engine
            if request.preferred_engine != "auto"
            else parsed.recommended_engine
        )

        notes = list(parsed.consistency_notes)
        if request.preferred_engine != "auto" and parsed.recommended_engine != request.preferred_engine:
            notes.append(
                f"Engine kept as caller-selected '{request.preferred_engine}' "
                f"(Gemini suggested '{parsed.recommended_engine}')."
            )

        return ContinuityBrief(
            enhanced_prompt=parsed.enhanced_prompt,
            updated_continuity_state=updated_state,
            consistency_notes=notes,
            negative_prompt=parsed.negative_prompt,
            recommended_engine=selected_engine,
            updated_interaction_id=interaction_id or updated_state.previous_interaction_id,
            analysis_mode="gemini_live",
            model_used=self.settings.gemini_model,
            used_fallback=False,
            is_placeholder=False,
        )
