"""Layer 1: API Gateway (FastAPI entry point).

Run locally:
    uvicorn main:app --reload --port 8000

Render.com start command:
    uvicorn main:app --host 0.0.0.0 --port $PORT
"""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import re
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import Settings, get_settings
from app.layers.gemini_orchestrator import (
    GeminiConfigurationError,
    GeminiOrchestrator,
    GeminiRateLimitError,
    GeminiUpstreamError,
)
from app.layers.render_engine import (
    RenderConfigurationError,
    RenderManager,
    RenderProviderError,
)
from app.layers.validator_router import (
    ContinuityValidationError,
    FrameValidationError,
    validate_and_route,
)
from app.schemas.pipeline import (
    JobStatusResponse,
    SceneGenerationRequest,
    SceneGenerationResponse,
)
from app.services.job_store import InMemoryJobStore
from app.utils.error_utils import scrub_secrets
from app.utils.frame_utils import ReferenceFrameFetchError

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("video_pipeline.gateway")

# Singletons shared across requests within the worker process
orchestrator_singleton = GeminiOrchestrator(settings)
job_store_singleton = InMemoryJobStore()
render_manager_singleton = RenderManager(
    settings=settings,
    job_store=job_store_singleton,
)

_SAFE_MEDIA_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]+\.(mp4|jpg|png|webp)$")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "Starting %s v%s (env=%s, gemini=%s, veo=%s, kling=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.is_gemini_configured,
        settings.is_veo_configured,
        settings.is_kling_configured,
    )
    yield
    await render_manager_singleton.shutdown()
    await orchestrator_singleton.aclose()
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "4-layer mobile-friendly video generation pipeline focused on "
        "frame-to-frame continuity using Frame Conditioning."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def request_context_and_size_guard(request: Request, call_next):
    """Attach X-Request-ID and reject oversized mobile uploads before parsing."""
    incoming_id = request.headers.get("X-Request-ID", "").strip()
    request_id = incoming_id[:64] if incoming_id else str(uuid.uuid4())
    request.state.request_id = request_id

    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            length_int = int(content_length)
        except ValueError:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": "invalid_content_length", "request_id": request_id},
            )
        if length_int > settings.max_request_body_bytes:
            max_mib = settings.max_request_body_bytes // (1024 * 1024)
            return JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={
                    "error": "payload_too_large",
                    "detail": f"Request body exceeds limit of {max_mib} MiB.",
                    "request_id": request_id,
                },
            )

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(ContinuityValidationError)
async def handle_continuity_error(request: Request, exc: ContinuityValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "continuity_validation_failed",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(FrameValidationError)
async def handle_frame_error(request: Request, exc: FrameValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "frame_validation_failed",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(ReferenceFrameFetchError)
async def handle_frame_fetch_error(request: Request, exc: ReferenceFrameFetchError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "reference_frame_fetch_failed",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(GeminiConfigurationError)
async def handle_gemini_config_error(request: Request, exc: GeminiConfigurationError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": "gemini_not_configured",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(RenderConfigurationError)
async def handle_render_config_error(request: Request, exc: RenderConfigurationError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": "render_engine_not_configured",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(GeminiRateLimitError)
async def handle_gemini_rate_limit(request: Request, exc: GeminiRateLimitError):
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "error": "gemini_rate_limited",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(GeminiUpstreamError)
async def handle_gemini_upstream_error(request: Request, exc: GeminiUpstreamError):
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "error": "gemini_upstream_error",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(RenderProviderError)
async def handle_render_provider_error(request: Request, exc: RenderProviderError):
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={
            "error": "render_provider_error",
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", None)
    secrets = (
        settings.gemini_api_key.get_secret_value().strip()
        if settings.gemini_api_key
        else None,
        settings.veo_api_key.get_secret_value().strip()
        if settings.veo_api_key
        else None,
        settings.kling_api_key.get_secret_value().strip()
        if settings.kling_api_key
        else None,
    )
    safe_msg = scrub_secrets(str(exc), secrets) or exc.__class__.__name__
    logger.exception(
        "Unhandled exception request_id=%s type=%s detail=%s",
        request_id,
        exc.__class__.__name__,
        safe_msg,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_server_error",
            "detail": f"Unexpected server error ({exc.__class__.__name__}): {safe_msg[:240]}",
            "request_id": request_id,
        },
    )


def get_orchestrator() -> GeminiOrchestrator:
    return orchestrator_singleton


def get_job_store() -> InMemoryJobStore:
    return job_store_singleton


def get_render_manager() -> RenderManager:
    return render_manager_singleton


_STATIC_UI_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", tags=["system"])
async def root(cfg: Settings = Depends(get_settings)):
    """Root status endpoint pointing clients to health, UI, and interactive API docs."""
    return {
        "status": "online",
        "service": "video-continuity-pipeline",
        "version": cfg.app_version,
        "ui": "/ui",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/ui", include_in_schema=False)
async def mobile_ui():
    """Serve the mobile-friendly single-page testing UI."""
    if not _STATIC_UI_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="UI bundle not found.",
        )
    return FileResponse(_STATIC_UI_PATH, media_type="text/html")


@app.get("/health", tags=["system"])
async def health_check(cfg: Settings = Depends(get_settings)):
    """Liveness endpoint for Render.com health checks (never exposes secrets)."""
    if cfg.is_gemini_configured:
        layer_3_status = "ready"
    elif cfg.allow_missing_key_fallback:
        layer_3_status = "fallback_ready"
    else:
        layer_3_status = "missing_api_key"

    if cfg.is_veo_configured and cfg.is_kling_configured:
        layer_4_status = "ready"
    elif cfg.is_veo_configured or cfg.is_kling_configured:
        layer_4_status = "partial"
    elif cfg.allow_render_mock_fallback:
        layer_4_status = "mock_fallback_ready"
    else:
        layer_4_status = "missing_api_key"

    return {
        "status": "ok",
        "version": cfg.app_version,
        "environment": cfg.environment,
        "gemini_configured": cfg.is_gemini_configured,
        "veo_configured": cfg.is_veo_configured,
        "kling_configured": cfg.is_kling_configured,
        "layers": {
            "layer_1_gateway": "ready",
            "layer_2_validator_router": "ready",
            "layer_3_gemini_orchestrator": layer_3_status,
            "layer_4_render_engine": layer_4_status,
        },
    }


_KNOWN_PIPELINE_ERRORS = (
    HTTPException,
    ContinuityValidationError,
    FrameValidationError,
    ReferenceFrameFetchError,
    GeminiConfigurationError,
    RenderConfigurationError,
    GeminiRateLimitError,
    GeminiUpstreamError,
    RenderProviderError,
)


def _configured_secrets(cfg: Settings) -> tuple[str | None, ...]:
    return (
        cfg.gemini_api_key.get_secret_value().strip() if cfg.gemini_api_key else None,
        cfg.veo_api_key.get_secret_value().strip() if cfg.veo_api_key else None,
        cfg.kling_api_key.get_secret_value().strip() if cfg.kling_api_key else None,
    )


def _unexpected_error_response(
    request: Request,
    exc: Exception,
    cfg: Settings,
    context_label: str,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    safe_msg = scrub_secrets(str(exc), _configured_secrets(cfg)) or exc.__class__.__name__
    logger.exception(
        "Unhandled error in %s request_id=%s type=%s detail=%s",
        context_label,
        request_id,
        type(exc).__name__,
        safe_msg,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_server_error",
            "detail": f"{type(exc).__name__}: {safe_msg}",
            "request_id": request_id,
        },
    )


@app.post(
    "/api/v1/scenes/validate",
    response_model=SceneGenerationResponse,
    status_code=status.HTTP_200_OK,
    tags=["pipeline"],
)
async def validate_scene(
    payload: SceneGenerationRequest,
    request: Request,
    cfg: Settings = Depends(get_settings),
) -> SceneGenerationResponse:
    """Layer 1 + Layer 2 only: validate frame & continuity state without invoking Layer 3/4."""
    try:
        route = validate_and_route(payload, cfg)
        return SceneGenerationResponse(
            request_id=request.state.request_id,
            session_id=payload.continuity_state.session_id,
            scene_index=payload.continuity_state.scene_index,
            status="validated_and_routed",
            route_decision=route,
        )
    except _KNOWN_PIPELINE_ERRORS:
        raise
    except Exception as exc:
        return _unexpected_error_response(request, exc, cfg, "/api/v1/scenes/validate")


@app.post(
    "/api/v1/scenes/generate",
    response_model=SceneGenerationResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["pipeline"],
)
async def generate_scene(
    payload: SceneGenerationRequest,
    request: Request,
    cfg: Settings = Depends(get_settings),
    orchestrator: GeminiOrchestrator = Depends(get_orchestrator),
    render_manager: RenderManager = Depends(get_render_manager),
) -> SceneGenerationResponse:
    """Full 4-layer entry point returning 202 immediately with a pollable job receipt."""
    try:
        # Layer 2: Validation & Routing
        route = validate_and_route(payload, cfg)

        # Layer 3: Gemini Orchestrator (Frame Conditioning analysis)
        brief = await orchestrator.build_continuity_brief(payload, route)

        # Layer 4: Non-blocking async job submission to Veo / Kling
        receipt = await render_manager.submit_job(payload, route, brief)

        logger.info(
            "Queued job_id=%s request_id=%s session=%s scene=%d mode=%s engine=%s analysis=%s mock=%s",
            receipt.job_id,
            request.state.request_id,
            payload.continuity_state.session_id,
            payload.continuity_state.scene_index,
            route.conditioning_mode,
            brief.recommended_engine,
            brief.analysis_mode,
            receipt.is_mock,
        )

        return SceneGenerationResponse(
            request_id=request.state.request_id,
            session_id=payload.continuity_state.session_id,
            scene_index=payload.continuity_state.scene_index,
            status="queued",
            route_decision=route,
            continuity_brief=brief,
            render_job=receipt,
        )
    except _KNOWN_PIPELINE_ERRORS:
        raise
    except Exception as exc:
        return _unexpected_error_response(request, exc, cfg, "/api/v1/scenes/generate")


@app.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    status_code=status.HTTP_200_OK,
    tags=["jobs"],
)
async def get_job_status(
    job_id: str,
    job_store: InMemoryJobStore = Depends(get_job_store),
) -> JobStatusResponse:
    """Poll render status, final video_url, and extracted last_frame for chaining."""
    job = await job_store.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' was not found.",
        )
    return job


@app.get("/media/{filename}", tags=["media"])
async def serve_local_media(
    filename: str,
    cfg: Settings = Depends(get_settings),
):
    """Serve locally persisted provider video bytes (safe filename allowlist)."""
    if not _SAFE_MEDIA_NAME_RE.match(filename):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid media filename.")

    base_dir = Path(cfg.media_storage_dir).resolve()
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_dir) or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media file not found.")

    return FileResponse(target)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=not settings.is_production)
