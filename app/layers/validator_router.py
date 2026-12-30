"""Layer 2: Validation & Routing layer.

Enforces Frame Conditioning continuity rules, validates reference frame
integrity/security, warns on drift risks, and determines which conditioning
mode and downstream render engine should handle the request.
"""

from app.config import Settings
from app.schemas.pipeline import (
    ConditioningMode,
    RenderEngine,
    RouteDecision,
    SceneGenerationRequest,
    ValidatedFrameInfo,
)
from app.utils.frame_utils import (
    FrameValidationError,
    validate_base64_frame,
    validate_reference_url,
)


class ContinuityValidationError(ValueError):
    """Raised when a request violates semantic continuity rules."""


_ROLE_TO_MODE: dict[str, ConditioningMode] = {
    "first_frame": "first_frame_conditioned",
    "last_frame": "last_frame_conditioned",
    "style_anchor": "style_anchored",
    "character_anchor": "character_anchored",
}


def validate_and_route(
    payload: SceneGenerationRequest,
    settings: Settings,
) -> RouteDecision:
    """Validate Layer 2 invariants and produce a routing decision for Layer 3."""
    state = payload.continuity_state
    warnings: list[str] = []

    # 1. Enforce frame-to-frame continuity invariant
    if state.scene_index > 0 and payload.reference_frame is None:
        if not payload.allow_hard_cut:
            raise ContinuityValidationError(
                "reference_frame is required when continuity_state.scene_index > 0 "
                "to maintain frame-to-frame continuity. Set allow_hard_cut=true "
                "only for an intentional scene reset."
            )
        warnings.append(
            "Hard cut requested on scene_index > 0 without a reference_frame; "
            "visual continuity may reset."
        )

    # 2. Validate reference frame if supplied
    frame_info: ValidatedFrameInfo | None = None
    if payload.reference_frame is not None:
        ref = payload.reference_frame
        if ref.base64_data is not None:
            decoded_bytes, detected_mime = validate_base64_frame(
                raw_input=ref.base64_data,
                max_bytes=settings.max_reference_frame_bytes,
                declared_mime=ref.mime_type,
            )
            frame_info = ValidatedFrameInfo(
                source_type="base64",
                frame_role=ref.frame_role,
                mime_type=detected_mime,
                decoded_bytes=decoded_bytes,
            )
        elif ref.url is not None:
            sanitized_url = validate_reference_url(
                url_str=str(ref.url),
                allow_http=settings.allow_http_reference_urls,
            )
            frame_info = ValidatedFrameInfo(
                source_type="url",
                frame_role=ref.frame_role,
                mime_type=ref.mime_type,
                sanitized_url=sanitized_url,
            )

    # 3. Emit non-fatal continuity advisories for mobile/client feedback
    if state.scene_index > 0:
        if not state.subject_locks:
            warnings.append(
                "subject_locks is empty; character appearance/wardrobe may drift."
            )
        if not state.lighting_profile:
            warnings.append(
                "lighting_profile is unset; exposure/color temperature may shift."
            )
        if payload.conditioning_strength < 0.4:
            warnings.append(
                "conditioning_strength < 0.4 weakens frame-to-frame adherence."
            )

    # 4. Determine conditioning mode
    if frame_info is not None:
        conditioning_mode = _ROLE_TO_MODE[frame_info.frame_role]
    elif state.scene_index > 0 and payload.allow_hard_cut:
        conditioning_mode = "hard_cut_reset"
    else:
        conditioning_mode = "text_to_video"

    # 5. Initial engine routing heuristic (refined later by Layer 3 Gemini Orchestrator)
    selected_engine, reason = _select_engine(payload, conditioning_mode)

    requires_gemini_analysis = (
        state.scene_index > 0
        or frame_info is not None
        or payload.preferred_engine == "auto"
    )

    return RouteDecision(
        conditioning_mode=conditioning_mode,
        selected_engine=selected_engine,
        engine_selection_reason=reason,
        requires_gemini_analysis=requires_gemini_analysis,
        frame_info=frame_info,
        warnings=warnings,
    )


def _select_engine(
    payload: SceneGenerationRequest,
    conditioning_mode: ConditioningMode,
) -> tuple[RenderEngine, str]:
    """Deterministic Layer 2 router prior to Gemini-based orchestration."""
    if payload.preferred_engine != "auto":
        return payload.preferred_engine, f"Caller explicitly selected '{payload.preferred_engine}'."

    state = payload.continuity_state
    # Placeholder routing heuristic:
    # - Longer clips or first-frame anchored vertical continuity default to Veo.
    # - Style/character anchor shots or shorter dynamic clips can route to Kling.
    if conditioning_mode in ("style_anchored", "character_anchored") and state.duration_seconds <= 5:
        return "kling", "Short anchor-conditioned shot routed to Kling (Layer 2 heuristic)."
    return "veo", "Default continuity pipeline route selected Veo (Layer 2 heuristic)."


__all__ = [
    "ContinuityValidationError",
    "FrameValidationError",
    "validate_and_route",
]
