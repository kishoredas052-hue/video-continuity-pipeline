"""Data contracts for Frame Conditioning and 4-layer pipeline routing."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, HttpUrl, model_validator

AspectRatio = Literal["9:16", "16:9", "1:1", "4:5"]
EngineChoice = Literal["auto", "veo", "kling"]
RenderEngine = Literal["veo", "kling"]
FrameRole = Literal[
    "first_frame",
    "last_frame",
    "style_anchor",
    "character_anchor",
]
SupportedImageMime = Literal["image/jpeg", "image/png", "image/webp"]
ConditioningMode = Literal[
    "text_to_video",
    "first_frame_conditioned",
    "last_frame_conditioned",
    "style_anchored",
    "character_anchored",
    "hard_cut_reset",
]


class CameraState(BaseModel):
    """Camera continuity parameters carried between consecutive shots."""

    shot_type: Optional[str] = Field(
        default=None,
        max_length=64,
        description="e.g., wide, medium, close-up, over-the-shoulder",
    )
    angle: Optional[str] = Field(
        default=None,
        max_length=64,
        description="e.g., eye-level, low-angle, dutch, aerial",
    )
    movement: Optional[str] = Field(
        default=None,
        max_length=80,
        description="e.g., static, slow dolly-in, pan-left, handheld",
    )
    lens_mm: Optional[int] = Field(
        default=None,
        ge=12,
        le=200,
        description="Focal length hint in millimeters",
    )


class ReferenceFrame(BaseModel):
    """Input frame used for conditioning (provide exactly one of url or base64_data)."""

    url: Optional[HttpUrl] = Field(
        default=None,
        description="HTTPS URL pointing to the reference frame image",
    )
    base64_data: Optional[str] = Field(
        default=None,
        description="Raw base64 image bytes or data URI (data:image/jpeg;base64,...)",
    )
    mime_type: Optional[SupportedImageMime] = Field(
        default=None,
        description="Optional explicit MIME type; inferred automatically for base64/data URIs",
    )
    frame_role: FrameRole = Field(
        default="first_frame",
        description="How the pipeline should condition the next shot on this frame",
    )

    @model_validator(mode="after")
    def validate_exclusive_source(self) -> "ReferenceFrame":
        has_url = self.url is not None
        has_b64 = bool(self.base64_data and self.base64_data.strip())
        if has_url == has_b64:
            raise ValueError(
                "Provide exactly one of 'url' or 'base64_data' for reference_frame."
            )
        return self


class ContinuityState(BaseModel):
    """Persistent visual and narrative state passed across shots to prevent drift."""

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9._-]+$",
        description="Client-assigned sequence/project identifier",
    )
    scene_index: int = Field(
        default=0,
        ge=0,
        le=500,
        description="Zero-based shot number inside the session (0 = opening shot)",
    )
    previous_interaction_id: Optional[str] = Field(
        default=None,
        max_length=256,
        description="Optional Gemini Interactions API ID from the previous turn",
    )
    previous_job_id: Optional[str] = Field(
        default=None,
        max_length=256,
        description="Optional render job ID from the previous shot",
    )
    subject_locks: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Immutable character/object traits (wardrobe, hair, appearance)",
    )
    props_locks: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Persistent props held by subjects or placed in the foreground/background",
    )
    environment_lock: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Location, architecture, weather, and time of day",
    )
    lighting_profile: Optional[str] = Field(
        default=None,
        max_length=300,
        description="Key/fill light direction, color temperature, shadows",
    )
    color_palette: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Dominant hex codes or concise color mood tags",
    )
    camera_state: Optional[CameraState] = None
    aspect_ratio: AspectRatio = Field(
        default="9:16",
        description="Mobile-first default is 9:16 vertical",
    )
    duration_seconds: int = Field(
        default=5,
        ge=3,
        le=15,
        description="Requested clip length in seconds",
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2_147_483_647,
        description="Optional determinism seed forwarded to render engine if supported",
    )


class SceneGenerationRequest(BaseModel):
    """Layer 1 API request payload for generating a conditioned video scene."""

    scene_prompt: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Action and narrative description for the next clip",
    )
    reference_frame: Optional[ReferenceFrame] = Field(
        default=None,
        description="Required when scene_index > 0 unless allow_hard_cut=True",
    )
    continuity_state: ContinuityState
    preferred_engine: EngineChoice = Field(
        default="auto",
        description="Target render backend, or 'auto' for Layer 2/3 routing",
    )
    conditioning_strength: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="How strongly the renderer should adhere to the reference frame",
    )
    allow_hard_cut: bool = Field(
        default=False,
        description="Explicitly bypass missing-frame enforcement for intentional scene resets",
    )

    @model_validator(mode="after")
    def strip_prompt(self) -> "SceneGenerationRequest":
        cleaned = self.scene_prompt.strip()
        if len(cleaned) < 3:
            raise ValueError("scene_prompt must contain at least 3 non-whitespace characters.")
        self.scene_prompt = cleaned
        return self


class ValidatedFrameInfo(BaseModel):
    """Metadata produced by Layer 2 after validating the reference frame."""

    source_type: Literal["url", "base64"]
    frame_role: FrameRole
    mime_type: Optional[SupportedImageMime] = None
    decoded_bytes: Optional[int] = None
    sanitized_url: Optional[str] = None


class RouteDecision(BaseModel):
    """Layer 2 routing output handed off to Layer 3 (Gemini Orchestrator)."""

    conditioning_mode: ConditioningMode
    selected_engine: RenderEngine
    engine_selection_reason: str
    requires_gemini_analysis: bool
    frame_info: Optional[ValidatedFrameInfo] = None
    warnings: list[str] = Field(default_factory=list)


class ContinuityBrief(BaseModel):
    """Structured output contract produced by Layer 3 (Gemini Orchestrator)."""

    enhanced_prompt: str = Field(
        ...,
        description="Video-ready prompt preserving character, lighting, props, and environment continuity",
    )
    updated_continuity_state: ContinuityState = Field(
        ...,
        description="Updated continuity state object to send with the next scene",
    )
    consistency_notes: list[str] = Field(
        default_factory=list,
        description="Brief notes on detected visual drift risks and how the prompt mitigates them",
    )
    negative_prompt: str = Field(
        default="",
        description="Specific visual artifacts or changes to avoid so continuity does not break",
    )
    recommended_engine: RenderEngine
    updated_interaction_id: Optional[str] = None
    analysis_mode: Literal["gemini_live", "fallback_no_api_key"] = "gemini_live"
    model_used: Optional[str] = None
    used_fallback: bool = False
    is_placeholder: bool = False


JobStatus = Literal["queued", "processing", "completed", "failed"]
FrameExtractionMethod = Literal[
    "ffmpeg",
    "mock_fallback",
    "reused_reference_fallback",
    "placeholder_fallback",
]


class ExtractedFrameInfo(BaseModel):
    """Last frame extracted from a completed clip for chaining into the next scene."""

    mime_type: SupportedImageMime
    extraction_method: FrameExtractionMethod
    is_fallback: bool = False
    note: Optional[str] = None
    reference_frame: ReferenceFrame = Field(
        ...,
        description="Ready-to-send reference_frame object for the next scene request",
    )


class RenderJobReceipt(BaseModel):
    """Immediate non-blocking receipt returned by Layer 4 on job submission."""

    job_id: str
    engine: RenderEngine
    status: JobStatus
    status_url: str
    preview_url: Optional[str] = None
    is_mock: bool = False
    is_placeholder: bool = False


class JobStatusResponse(BaseModel):
    """Polling response returned by GET /jobs/{job_id}."""

    job_id: str
    session_id: str
    scene_index: int
    engine: RenderEngine
    status: JobStatus
    progress: int = Field(default=0, ge=0, le=100)
    message: Optional[str] = None
    video_url: Optional[str] = None
    last_frame: Optional[ExtractedFrameInfo] = None
    continuity_brief: Optional[ContinuityBrief] = None
    provider_job_id: Optional[str] = None
    error: Optional[str] = None
    is_mock: bool = False
    created_at: str
    updated_at: str


class SceneGenerationResponse(BaseModel):
    """Structured response returned by Layer 1 API Gateway."""

    request_id: str
    session_id: str
    scene_index: int
    status: Literal["validated_and_routed", "queued"]
    route_decision: RouteDecision
    continuity_brief: Optional[ContinuityBrief] = None
    render_job: Optional[RenderJobReceipt] = None
