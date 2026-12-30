"""Unit tests for Layer 4 Veo/Kling adapters, async job polling, and frame extraction."""

import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.layers.gemini_orchestrator import GeminiOrchestrator
from app.layers.render_engine import (
    KlingConnector,
    RenderEngineRegistry,
    RenderManager,
    RenderProviderError,
    VeoConnector,
)
from app.layers.validator_router import validate_and_route
from app.schemas.pipeline import ContinuityBrief, ReferenceFrame, SceneGenerationRequest
from app.services.job_store import InMemoryJobStore
from app.utils.video_frame_extractor import extract_last_frame
from main import app, get_job_store, get_orchestrator, get_render_manager

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
)
_TINY_PNG_B64 = base64.b64encode(_TINY_PNG).decode("ascii")
_TINY_PNG_DATA_URI = f"data:image/png;base64,{_TINY_PNG_B64}"
_FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def _make_request(
    *,
    scene_index: int = 1,
    preferred_engine: str = "veo",
    reference_frame: dict | None = None,
) -> dict:
    return {
        "scene_prompt": "Slow dolly-in as rain intensifies around her.",
        "reference_frame": reference_frame
        or {"base64_data": _TINY_PNG_DATA_URI, "frame_role": "first_frame"},
        "continuity_state": {
            "session_id": "sess_layer4",
            "scene_index": scene_index,
            "subject_locks": ["woman in black trench coat"],
            "lighting_profile": "cool cyan rim light",
            "aspect_ratio": "9:16",
            "duration_seconds": 5,
        },
        "preferred_engine": preferred_engine,
    }


def _make_brief(req: SceneGenerationRequest, engine: str = "veo") -> ContinuityBrief:
    return ContinuityBrief(
        enhanced_prompt=f"Enhanced: {req.scene_prompt}",
        updated_continuity_state=req.continuity_state.model_copy(deep=True),
        consistency_notes=["Locked wardrobe and cyan lighting."],
        negative_prompt="wardrobe change, flicker, watermark",
        recommended_engine=engine,
        analysis_mode="fallback_no_api_key",
        used_fallback=True,
        is_placeholder=True,
    )


def test_async_job_submission_polling_and_scene_chaining():
    cfg = Settings(
        environment="development",
        gemini_api_key=None,
        veo_api_key=None,
        kling_api_key=None,
        mock_render_delay_seconds=0.0,
    )
    store = InMemoryJobStore()
    manager = RenderManager(settings=cfg, job_store=store)
    orch = GeminiOrchestrator(cfg)

    app.dependency_overrides[get_orchestrator] = lambda: orch
    app.dependency_overrides[get_job_store] = lambda: store
    app.dependency_overrides[get_render_manager] = lambda: manager
    try:
        with TestClient(app) as client:
            # Shot 1 submission returns immediately with 202 + pollable status_url
            resp = client.post("/api/v1/scenes/generate", json=_make_request(scene_index=1))
            assert resp.status_code == 202
            receipt = resp.json()["render_job"]
            assert receipt["status"] == "queued"
            assert receipt["status_url"] == f"/jobs/{receipt['job_id']}"
            assert receipt["is_mock"] is True

            # Poll until completed
            job_data = None
            for _ in range(20):
                poll = client.get(receipt["status_url"])
                assert poll.status_code == 200
                job_data = poll.json()
                if job_data["status"] in ("completed", "failed"):
                    break

            assert job_data is not None
            assert job_data["status"] == "completed"
            assert job_data["progress"] == 100
            assert job_data["video_url"].endswith(f"{receipt['job_id']}.mp4")
            assert job_data["last_frame"]["extraction_method"] == "mock_fallback"

            # Extracted last_frame chains directly into Shot 2
            next_ref = job_data["last_frame"]["reference_frame"]
            shot2_resp = client.post(
                "/api/v1/scenes/validate",
                json=_make_request(scene_index=2, reference_frame=next_ref),
            )
            assert shot2_resp.status_code == 200
            assert shot2_resp.json()["route_decision"]["conditioning_mode"] == "first_frame_conditioned"

            # Unknown job returns 404
            missing = client.get("/jobs/job_does_not_exist")
            assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_missing_render_keys_return_503_in_production():
    cfg = Settings(
        environment="production",
        gemini_api_key="prod-gemini-key",
        veo_api_key=None,
        kling_api_key=None,
    )
    store = InMemoryJobStore()
    manager = RenderManager(settings=cfg, job_store=store)
    fake_orch = SimpleNamespace(
        build_continuity_brief=AsyncMock(
            return_value=_make_brief(
                SceneGenerationRequest.model_validate(_make_request(preferred_engine="kling")),
                engine="kling",
            )
        ),
        aclose=AsyncMock(),
    )

    app.dependency_overrides[get_orchestrator] = lambda: fake_orch
    app.dependency_overrides[get_job_store] = lambda: store
    app.dependency_overrides[get_render_manager] = lambda: manager
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/scenes/generate",
                json=_make_request(preferred_engine="kling"),
            )
            assert resp.status_code == 503
            assert resp.json()["error"] == "render_engine_not_configured"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_veo_connector_polls_and_returns_video_bytes():
    cfg = Settings(
        environment="development",
        veo_api_key="test-veo-key",
        render_poll_interval_seconds=0.001,
        render_timeout_seconds=5.0,
    )
    mock_create = AsyncMock(
        return_value=SimpleNamespace(id="veo_int_1", status="in_progress", output_video=None)
    )
    mock_get = AsyncMock(
        return_value=SimpleNamespace(
            id="veo_int_1",
            status="completed",
            output_video=SimpleNamespace(
                uri=None,
                data=base64.b64encode(_FAKE_MP4).decode("ascii"),
            ),
        )
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(create=mock_create, get=mock_get),
            aclose=AsyncMock(),
        )
    )

    req = SceneGenerationRequest.model_validate(_make_request(preferred_engine="veo"))
    route = validate_and_route(req, cfg)
    brief = _make_brief(req, engine="veo")
    progress_events: list[tuple[int, str | None]] = []

    async def on_progress(pct: int, _pid: str | None = None, msg: str | None = None) -> None:
        progress_events.append((pct, msg))

    connector = VeoConnector(cfg, client=fake_client)
    result = await connector.render(
        job_id="job_veo_test",
        request=req,
        route=route,
        brief=brief,
        on_progress=on_progress,
    )

    assert result.provider_job_id == "veo_int_1"
    assert result.video_bytes == _FAKE_MP4
    assert result.is_mock is False
    assert [p for p, _m in progress_events] == [20, 40, 45]
    assert "Sending request to Veo" in (progress_events[0][1] or "")
    assert "elapsed" in (progress_events[1][1] or "")
    assert "elapsed" in (progress_events[2][1] or "")
    mock_create.assert_awaited_once()
    mock_get.assert_awaited_once_with("veo_int_1")

    create_kwargs = mock_create.call_args.kwargs
    assert "Avoid: wardrobe change" in create_kwargs["input"][1]["text"]
    assert create_kwargs["input"][0]["type"] == "image"
    assert create_kwargs["response_format"] == {
        "type": "video",
        "delivery": "uri",
        "duration": "5s",
        "aspect_ratio": "9:16",
    }


@pytest.mark.anyio
async def test_veo_connector_downloads_files_api_uri():
    cfg = Settings(
        environment="development",
        veo_api_key="test-veo-key",
        render_poll_interval_seconds=0.001,
        render_timeout_seconds=10.0,
    )
    file_uri = "https://generativelanguage.googleapis.com/files/abc123xyz"
    mock_create = AsyncMock(
        return_value=SimpleNamespace(
            id="veo_int_uri",
            status="completed",
            output_video=SimpleNamespace(uri=file_uri, data=None),
        )
    )
    mock_files_get = lambda name: SimpleNamespace(
        state=SimpleNamespace(name="ACTIVE")
    )
    mock_files_download = lambda file: _FAKE_MP4
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(create=mock_create, get=AsyncMock()),
            aclose=AsyncMock(),
        ),
        files=SimpleNamespace(get=mock_files_get, download=mock_files_download),
    )

    req = SceneGenerationRequest.model_validate(_make_request(preferred_engine="veo"))
    route = validate_and_route(req, cfg)
    brief = _make_brief(req, engine="veo")
    connector = VeoConnector(cfg, client=fake_client)
    result = await connector.render(
        job_id="job_veo_uri",
        request=req,
        route=route,
        brief=brief,
        on_progress=AsyncMock(),
    )

    assert result.provider_job_id == "veo_int_uri"
    assert result.video_bytes == _FAKE_MP4
    assert result.video_url is None  # Downloaded locally for /media/{job_id}.mp4
    assert result.is_mock is False


@pytest.mark.anyio
async def test_kling_connector_submits_and_polls_until_succeed():
    cfg = Settings(
        environment="development",
        kling_api_key="test-kling-key",
        kling_api_base_url="https://api.klingai.test",
        render_poll_interval_seconds=0.001,
        render_timeout_seconds=5.0,
    )
    captured_auth: list[str] = []
    poll_count = 0

    def handler(http_req: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        captured_auth.append(http_req.headers.get("authorization", ""))
        if http_req.method == "POST":
            assert http_req.url.path == "/v1/videos/image2video"
            return httpx.Response(200, json={"data": {"task_id": "kling_task_99"}})
        poll_count += 1
        assert http_req.url.path == "/v1/videos/image2video/kling_task_99"
        if poll_count == 1:
            return httpx.Response(200, json={"data": {"task_status": "processing"}})
        return httpx.Response(
            200,
            json={
                "data": {
                    "task_status": "succeed",
                    "task_result": {
                        "videos": [{"url": "https://cdn.klingai.test/out/clip.mp4"}]
                    },
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        req = SceneGenerationRequest.model_validate(_make_request(preferred_engine="kling"))
        route = validate_and_route(req, cfg)
        brief = _make_brief(req, engine="kling")
        connector = KlingConnector(cfg, http_client=http_client)
        result = await connector.render(
            job_id="job_kling_test",
            request=req,
            route=route,
            brief=brief,
            on_progress=AsyncMock(),
        )

    assert result.provider_job_id == "kling_task_99"
    assert result.video_url == "https://cdn.klingai.test/out/clip.mp4"
    assert result.is_mock is False
    assert poll_count == 2
    assert all(a == "Bearer test-kling-key" for a in captured_auth)


@pytest.mark.anyio
async def test_failed_provider_updates_job_status_to_failed():
    cfg = Settings(environment="development", veo_api_key="test-key")
    store = InMemoryJobStore()
    registry = RenderEngineRegistry(cfg)

    class FailingConnector(VeoConnector):
        async def render(self, **kwargs):
            await kwargs["on_progress"](20, None)
            raise RenderProviderError("Simulated upstream outage")

    registry.register("veo", FailingConnector(cfg))
    manager = RenderManager(settings=cfg, job_store=store, registry=registry)

    req = SceneGenerationRequest.model_validate(_make_request(preferred_engine="veo"))
    route = validate_and_route(req, cfg)
    brief = _make_brief(req, engine="veo")
    with patch("app.layers.render_engine.logger.exception") as mock_log_exc:
        receipt = await manager.submit_job(req, route, brief)

        # Allow background task to finish
        for _ in range(20):
            status_rec = await store.get(receipt.job_id)
            if status_rec and status_rec.status == "failed":
                break
            await asyncio.sleep(0.01)

    assert status_rec is not None
    assert status_rec.status == "failed"
    assert status_rec.error == "RenderProviderError: Simulated upstream outage"
    mock_log_exc.assert_called_once()


@pytest.mark.anyio
async def test_hanging_veo_worker_times_out_and_marks_failed():
    cfg = Settings(
        environment="development",
        veo_api_key="test-key",
        render_timeout_seconds=0.08,
    )
    store = InMemoryJobStore()
    registry = RenderEngineRegistry(cfg)

    class HangingConnector(VeoConnector):
        async def render(self, **kwargs):
            await kwargs["on_progress"](20, None, "Sending request to Veo")
            await asyncio.sleep(10)  # Simulate hung SDK socket

    registry.register("veo", HangingConnector(cfg))
    manager = RenderManager(settings=cfg, job_store=store, registry=registry)

    req = SceneGenerationRequest.model_validate(_make_request(preferred_engine="veo"))
    route = validate_and_route(req, cfg)
    brief = _make_brief(req, engine="veo")
    with patch("app.layers.render_engine.logger.exception") as mock_log_exc:
        receipt = await manager.submit_job(req, route, brief)

        status_rec = None
        for _ in range(30):
            status_rec = await store.get(receipt.job_id)
            if status_rec and status_rec.status == "failed":
                break
            await asyncio.sleep(0.02)

    assert status_rec is not None
    assert status_rec.status == "failed"
    assert status_rec.message == "Timed out"
    assert (status_rec.error or "").startswith("TimeoutError:")
    mock_log_exc.assert_called_once()


@pytest.mark.anyio
async def test_extract_last_frame_fallbacks_and_ffmpeg_path():
    prev_ref = ReferenceFrame(base64_data=_TINY_PNG_DATA_URI, frame_role="first_frame")

    # 1. Mock fallback preserves prior reference frame
    mock_res = await extract_last_frame(is_mock=True, previous_reference=prev_ref)
    assert mock_res.extraction_method == "mock_fallback"
    assert mock_res.is_fallback is True
    assert mock_res.reference_frame.frame_role == "first_frame"

    # 2. Missing ffmpeg falls back cleanly
    with patch("app.utils.video_frame_extractor.shutil.which", return_value=None):
        no_ff = await extract_last_frame(video_bytes=_FAKE_MP4, previous_reference=prev_ref)
    assert no_ff.extraction_method == "reused_reference_fallback"
    assert no_ff.is_fallback is True

    # 3. Missing ffmpeg with no previous_reference still returns valid PNG data URI
    with patch("app.utils.video_frame_extractor.shutil.which", return_value=None):
        placeholder = await extract_last_frame(video_bytes=_FAKE_MP4, previous_reference=None)
    assert placeholder.extraction_method == "placeholder_fallback"
    assert placeholder.reference_frame.base64_data.startswith("data:image/png;base64,")

    # 4. When ffmpeg exists, extracted JPEG is wrapped as first_frame ReferenceFrame
    fake_jpeg = b"\xff\xd8\xff\xe0fakejpeg"
    with (
        patch("app.utils.video_frame_extractor.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "app.utils.video_frame_extractor._run_ffmpeg_last_frame",
            new=AsyncMock(return_value=fake_jpeg),
        ),
    ):
        extracted = await extract_last_frame(video_bytes=_FAKE_MP4, previous_reference=prev_ref)
    assert extracted.extraction_method == "ffmpeg"
    assert extracted.is_fallback is False
    assert extracted.mime_type == "image/jpeg"
    assert extracted.reference_frame.base64_data.startswith("data:image/jpeg;base64,")


def test_media_route_rejects_invalid_filenames(tmp_path: Path):
    client = TestClient(app)
    assert client.get("/media/secret.txt").status_code == 400
    assert client.get("/media/..%2Fsecret.mp4").status_code in (400, 404)
    assert client.get("/media/job_nonexistent.mp4").status_code == 404
