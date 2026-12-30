"""Unit tests for Layer 3 GeminiOrchestrator and FastAPI wiring."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import pytest

from app.config import Settings
from app.layers.gemini_orchestrator import GeminiOrchestrator
from app.utils.frame_utils import FrameValidationError, fetch_reference_frame_bytes
from main import app, get_orchestrator

# Minimal valid 1x1 PNG bytes
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
)
_TINY_PNG_B64 = base64.b64encode(_TINY_PNG).decode("ascii")
_TINY_PNG_DATA_URI = f"data:image/png;base64,{_TINY_PNG_B64}"


def _make_fake_client(output_dict: dict, interaction_id: str = "int_next_123"):
    mock_create = AsyncMock(
        return_value=SimpleNamespace(
            id=interaction_id,
            output_text=json.dumps(output_dict),
        )
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(create=mock_create),
            aclose=AsyncMock(),
        )
    )
    return fake_client, mock_create


def _sample_gemini_json(recommended_engine: str = "veo") -> dict:
    return {
        "enhanced_prompt": (
            "Medium eye-level dolly-in shot continuing directly from the reference frame. "
            "The woman in the matte black trench coat and brass umbrella turns toward camera "
            "in the rain-slicked neon alley under cool cyan rim light from frame right."
        ),
        "negative_prompt": (
            "wardrobe change, missing brass umbrella, shifted warm lighting, "
            "different alley geometry, warped lens, watermark"
        ),
        "consistency_notes": [
            "Prompt omitted the brass umbrella from props_locks; reinserted to prevent prop disappearance.",
            "Locked cool cyan rim light from frame right to match the reference frame.",
        ],
        "recommended_engine": recommended_engine,
        "updated_subject_locks": ["woman in matte black trench coat", "short bob hair"],
        "updated_props_locks": ["folded brass umbrella"],
        "updated_environment_lock": "rain-slicked neon alley at dusk",
        "updated_lighting_profile": "cool cyan rim light from frame right",
        "updated_color_palette": ["#0B1020", "#22D3EE", "#E11D48"],
        "updated_camera_state": {
            "shot_type": "medium close-up",
            "angle": "eye-level",
            "movement": "slow dolly-in",
            "lens_mm": 35,
        },
    }


def _sample_request_body(
    preferred_engine: str = "auto",
    reference_frame: dict | None = None,
    previous_interaction_id: str | None = "int_prev_001",
) -> dict:
    return {
        "scene_prompt": "She turns toward camera as wind lifts her jacket.",
        "reference_frame": reference_frame
        or {"base64_data": _TINY_PNG_DATA_URI, "frame_role": "first_frame"},
        "continuity_state": {
            "session_id": "reel_042",
            "scene_index": 1,
            "previous_interaction_id": previous_interaction_id,
            "subject_locks": ["woman in matte black trench coat"],
            "props_locks": ["folded brass umbrella"],
            "environment_lock": "rain-slicked neon alley at dusk",
            "lighting_profile": "cool cyan rim light from frame right",
            "camera_state": {
                "shot_type": "medium",
                "angle": "eye-level",
                "movement": "static",
                "lens_mm": 35,
            },
            "aspect_ratio": "9:16",
            "duration_seconds": 5,
        },
        "preferred_engine": preferred_engine,
        "conditioning_strength": 0.9,
    }


def test_live_gemini_multimodal_structured_output_via_route():
    cfg = Settings(
        environment="development",
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_thinking_level="minimal",
    )
    fake_client, mock_create = _make_fake_client(_sample_gemini_json(recommended_engine="veo"))
    orch = GeminiOrchestrator(cfg, client=fake_client)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/scenes/generate", json=_sample_request_body())
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 202
    body = resp.json()
    brief = body["continuity_brief"]

    assert brief["analysis_mode"] == "gemini_live"
    assert brief["used_fallback"] is False
    assert brief["is_placeholder"] is False
    assert brief["model_used"] == "gemini-3.5-flash-lite"
    assert "brass umbrella" in brief["enhanced_prompt"]
    assert "missing brass umbrella" in brief["negative_prompt"]
    assert len(brief["consistency_notes"]) == 2

    # Server-owned continuity fields must never be overwritten by LLM output
    updated = brief["updated_continuity_state"]
    assert updated["session_id"] == "reel_042"
    assert updated["scene_index"] == 1
    assert updated["aspect_ratio"] == "9:16"
    assert updated["previous_interaction_id"] == "int_next_123"
    assert updated["camera_state"]["shot_type"] == "medium close-up"
    assert updated["props_locks"] == ["folded brass umbrella"]

    # Verify multimodal payload + thinking_level + JSON schema + interaction chaining
    mock_create.assert_awaited_once()
    kwargs = mock_create.call_args.kwargs
    assert kwargs["model"] == "gemini-3.5-flash-lite"
    assert kwargs["generation_config"] == {"thinking_level": "minimal"}
    assert kwargs["previous_interaction_id"] == "int_prev_001"
    assert kwargs["response_format"]["mime_type"] == "application/json"
    assert kwargs["response_format"]["type"] == "text"
    parts = kwargs["input"]
    text_parts = [p for p in parts if p["type"] == "text"]
    assert text_parts and "props_locks" in text_parts[0]["text"]
    assert _TINY_PNG_B64 not in text_parts[0]["text"]
    assert any(
        p["type"] == "image"
        and p["mime_type"] == "image/png"
        and p["data"] == _TINY_PNG_B64
        and p.get("resolution") == "medium"
        for p in parts
    )


def test_explicit_preferred_engine_overrides_gemini_recommendation():
    cfg = Settings(environment="development", gemini_api_key="test-key")
    fake_client, _ = _make_fake_client(_sample_gemini_json(recommended_engine="veo"))
    orch = GeminiOrchestrator(cfg, client=fake_client)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/scenes/generate",
            json=_sample_request_body(preferred_engine="kling"),
        )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 202
    brief = resp.json()["continuity_brief"]
    assert brief["recommended_engine"] == "kling"
    assert resp.json()["render_job"]["engine"] == "kling"
    assert any("caller-selected 'kling'" in note for note in brief["consistency_notes"])


def test_missing_api_key_uses_fallback_in_development():
    cfg = Settings(environment="development", gemini_api_key=None)
    orch = GeminiOrchestrator(cfg)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/scenes/generate", json=_sample_request_body())
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 202
    brief = resp.json()["continuity_brief"]
    assert brief["analysis_mode"] == "fallback_no_api_key"
    assert brief["used_fallback"] is True
    assert "folded brass umbrella" in brief["enhanced_prompt"]
    assert "cool cyan rim light" in brief["enhanced_prompt"]
    assert brief["negative_prompt"]
    assert brief["updated_continuity_state"]["session_id"] == "reel_042"


def test_missing_api_key_returns_503_in_production():
    cfg = Settings(environment="production", gemini_api_key=None)
    orch = GeminiOrchestrator(cfg)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/scenes/generate", json=_sample_request_body())
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 503
    assert resp.json()["error"] == "gemini_not_configured"


def test_gemini_rate_limit_maps_to_429():
    cfg = Settings(environment="development", gemini_api_key="test-key")
    fake_client, mock_create = _make_fake_client(_sample_gemini_json())
    mock_create.side_effect = genai_errors.ClientError(429, {"error": {"message": "Quota exceeded"}})
    orch = GeminiOrchestrator(cfg, client=fake_client)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/scenes/generate", json=_sample_request_body())
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 429
    assert resp.json()["error"] == "gemini_rate_limited"


def test_gemini_server_error_and_invalid_json_map_to_502():
    cfg = Settings(environment="development", gemini_api_key="test-key")
    fake_client, mock_create = _make_fake_client(_sample_gemini_json())
    mock_create.side_effect = genai_errors.ServerError(503, {"error": {"message": "Unavailable"}})
    orch = GeminiOrchestrator(cfg, client=fake_client)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        resp1 = client.post("/api/v1/scenes/generate", json=_sample_request_body())

        mock_create.side_effect = None
        mock_create.return_value = SimpleNamespace(id="int_bad", output_text="{not valid json")
        resp2 = client.post("/api/v1/scenes/generate", json=_sample_request_body())
    finally:
        app.dependency_overrides.clear()

    assert resp1.status_code == 502
    assert resp1.json()["error"] == "gemini_upstream_error"
    assert resp2.status_code == 502
    assert resp2.json()["error"] == "gemini_upstream_error"


def test_remote_url_reference_frame_forwarded_as_inline_image():
    cfg = Settings(environment="development", gemini_api_key="test-key")
    fake_client, mock_create = _make_fake_client(_sample_gemini_json())
    orch = GeminiOrchestrator(cfg, client=fake_client)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        with patch(
            "app.layers.gemini_orchestrator.fetch_reference_frame_bytes",
            new=AsyncMock(return_value=(_TINY_PNG, "image/png")),
        ) as mock_fetch:
            client = TestClient(app)
            resp = client.post(
                "/api/v1/scenes/generate",
                json=_sample_request_body(
                    reference_frame={
                        "url": "https://cdn.example.com/shots/last_frame.png",
                        "frame_role": "first_frame",
                    }
                ),
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 202
    mock_fetch.assert_awaited_once()
    parts = mock_create.call_args.kwargs["input"]
    assert any(p["type"] == "image" and p["data"] == _TINY_PNG_B64 for p in parts)


@pytest.mark.anyio
async def test_fetch_reference_frame_blocks_dns_to_private_ip():
    fake_addr_info = [(2, 1, 6, "", ("10.0.0.5", 443))]
    with patch("app.utils.frame_utils.socket.getaddrinfo", return_value=fake_addr_info):
        with pytest.raises(FrameValidationError, match="non-public IP"):
            await fetch_reference_frame_bytes(
                "https://rebind.example.com/frame.png",
                max_bytes=1024 * 1024,
                timeout_seconds=5.0,
            )


def test_interactions_api_errors_mapped_cleanly_without_raw_500():
    import httpx
    from google.genai import _interactions_errors as interactions_errors

    secret = "AIzaSySecretKey1234567890abcdefghijklmnop"
    cfg = Settings(environment="development", gemini_api_key=secret)
    fake_client, mock_create = _make_fake_client(_sample_gemini_json())
    orch = GeminiOrchestrator(cfg, client=fake_client)

    req_400 = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions")
    resp_400 = httpx.Response(
        400,
        json={"error": {"message": f"Invalid schema for key {secret}"}},
        request=req_400,
    )
    resp_429 = httpx.Response(
        429,
        json={"error": {"message": "Rate limit reached"}},
        request=req_400,
    )
    resp_401 = httpx.Response(
        401,
        json={"error": {"message": "API key not valid"}},
        request=req_400,
    )

    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app, raise_server_exceptions=False)

        # 400 BadRequestError -> clean 502 JSON with secret scrubbed
        mock_create.side_effect = interactions_errors.BadRequestError(
            "bad request", response=resp_400, body=resp_400.json()
        )
        r1 = client.post("/api/v1/scenes/generate", json=_sample_request_body())
        assert r1.status_code == 502
        body1 = r1.json()
        assert body1["error"] == "gemini_upstream_error"
        assert "HTTP 400" in body1["detail"]
        assert secret not in body1["detail"]
        assert "[REDACTED]" in body1["detail"]

        # 429 RateLimitError -> 429 JSON
        mock_create.side_effect = interactions_errors.RateLimitError(
            "rate limit", response=resp_429, body=resp_429.json()
        )
        r2 = client.post("/api/v1/scenes/generate", json=_sample_request_body())
        assert r2.status_code == 429
        assert r2.json()["error"] == "gemini_rate_limited"

        # 401 AuthenticationError -> 502 JSON with clear guidance
        mock_create.side_effect = interactions_errors.AuthenticationError(
            "unauthorized", response=resp_401, body=resp_401.json()
        )
        r3 = client.post("/api/v1/scenes/generate", json=_sample_request_body())
        assert r3.status_code == 502
        assert "HTTP 401" in r3.json()["detail"]

        # Unexpected exception on /generate -> structured JSON 500 with exact Type: message
        mock_create.side_effect = RuntimeError(f"boom with {secret}")
        r4 = client.post("/api/v1/scenes/generate", json=_sample_request_body())
        assert r4.status_code == 500
        body4 = r4.json()
        assert body4["error"] == "internal_server_error"
        assert body4["detail"].startswith("RuntimeError: boom with ")
        assert secret not in body4["detail"]

        # Unexpected exception on /validate -> structured JSON 500 with exact Type: message
        with patch("main.validate_and_route", side_effect=ValueError(f"bad state {secret}")):
            r5 = client.post("/api/v1/scenes/validate", json=_sample_request_body())
        assert r5.status_code == 500
        body5 = r5.json()
        assert body5["error"] == "internal_server_error"
        assert body5["detail"].startswith("ValueError: bad state ")
        assert secret not in body5["detail"]
    finally:
        app.dependency_overrides.clear()
