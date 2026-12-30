"""Unit tests for Layer 1 & Layer 2 validation and routing logic."""

import base64

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

# Minimal valid 1x1 PNG image bytes
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
)
_TINY_PNG_B64 = base64.b64encode(_TINY_PNG).decode("ascii")
_TINY_PNG_DATA_URI = f"data:image/png;base64,{_TINY_PNG_B64}"


def test_health_does_not_leak_secrets():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["gemini_configured"], bool)
    assert "gemini_api_key" not in str(body).lower()


def test_root_and_docs_available():
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    root_body = root_resp.json()
    assert root_body["status"] == "online"
    assert root_body["service"] == "video-continuity-pipeline"
    assert root_body["ui"] == "/ui"
    assert root_body["health"] == "/health"
    assert root_body["docs"] == "/docs"

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    assert "Swagger UI" in docs_resp.text

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    assert openapi_resp.json()["info"]["title"] == "Video Continuity Pipeline"

    ui_resp = client.get("/ui")
    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers["content-type"]
    assert "Continuity Studio" in ui_resp.text
    assert "Use Last Frame for Next Scene" in ui_resp.text


def test_opening_scene_without_frame_routes_text_to_video():
    resp = client.post(
        "/api/v1/scenes/validate",
        json={
            "scene_prompt": "Slow pan across a rain-slicked neon alley at dusk.",
            "continuity_state": {"session_id": "demo_01", "scene_index": 0},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["route_decision"]["conditioning_mode"] == "text_to_video"
    assert body["route_decision"]["selected_engine"] == "veo"


def test_followup_scene_requires_reference_frame():
    resp = client.post(
        "/api/v1/scenes/validate",
        json={
            "scene_prompt": "Character steps into the glowing doorway.",
            "continuity_state": {"session_id": "demo_01", "scene_index": 1},
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "continuity_validation_failed"


def test_followup_scene_allows_explicit_hard_cut():
    resp = client.post(
        "/api/v1/scenes/validate",
        json={
            "scene_prompt": "Cut to bright morning kitchen interior.",
            "continuity_state": {"session_id": "demo_01", "scene_index": 1},
            "allow_hard_cut": True,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["route_decision"]["conditioning_mode"] == "hard_cut_reset"


def test_base64_data_uri_png_accepted():
    resp = client.post(
        "/api/v1/scenes/generate",
        json={
            "scene_prompt": "She turns toward camera as wind lifts her jacket.",
            "reference_frame": {
                "base64_data": _TINY_PNG_DATA_URI,
                "frame_role": "first_frame",
            },
            "continuity_state": {
                "session_id": "demo_02",
                "scene_index": 1,
                "subject_locks": ["woman in matte black trench coat"],
                "lighting_profile": "cool cyan rim light from right",
            },
        },
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["route_decision"]["conditioning_mode"] == "first_frame_conditioned"
    assert body["route_decision"]["frame_info"]["mime_type"] == "image/png"
    assert body["render_job"]["is_placeholder"] is True
    assert body["continuity_brief"]["is_placeholder"] is True


def test_rejects_spoofed_base64_bytes():
    fake_b64 = base64.b64encode(b"definitely-not-an-image").decode("ascii")
    resp = client.post(
        "/api/v1/scenes/validate",
        json={
            "scene_prompt": "Camera tracks left.",
            "reference_frame": {"base64_data": fake_b64},
            "continuity_state": {"session_id": "demo_03", "scene_index": 1},
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "frame_validation_failed"


def test_rejects_ssrf_localhost_and_private_ip():
    for bad_url in [
        "https://localhost/frame.png",
        "https://127.0.0.1/frame.png",
        "https://169.254.169.254/latest/meta-data/",
        "http://example.com/frame.png",
    ]:
        resp = client.post(
            "/api/v1/scenes/validate",
            json={
                "scene_prompt": "Camera pushes in.",
                "reference_frame": {"url": bad_url},
                "continuity_state": {"session_id": "demo_04", "scene_index": 1},
            },
        )
        assert resp.status_code == 422, f"Expected 422 for {bad_url}"


def test_style_anchor_short_clip_routes_to_kling():
    resp = client.post(
        "/api/v1/scenes/validate",
        json={
            "scene_prompt": "Quick whip pan to the neon sign.",
            "reference_frame": {
                "url": "https://cdn.example.com/frames/shot0.png",
                "frame_role": "style_anchor",
            },
            "continuity_state": {
                "session_id": "demo_05",
                "scene_index": 1,
                "duration_seconds": 5,
                "subject_locks": ["neon ramen sign"],
                "lighting_profile": "warm magenta glow",
            },
        },
    )
    assert resp.status_code == 200
    assert resp.json()["route_decision"]["selected_engine"] == "kling"
