"""End-to-end API contract, error envelope, and OpenAPI schema synchronization tests."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from minbpe_studio.api import create_app
from minbpe_studio.config import StudioSettings
from minbpe_studio.engine import StudioEngine
from pydantic import ValidationError


def test_all_api_endpoints_and_openapi_exact_sync() -> None:
    """Exercise all 8 contract routes, error statuses, and OpenAPI file sync."""
    app = create_app(StudioSettings(max_input_bytes=4096, chunk_cache_size=128))
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        m = client.get("/api/v1/meta")
        assert m.status_code == 200
        assert (
            m.json()["upstream_commit_sha"]
            == "1acefe89412b20245db5a22d2a02001e547dc602"
        )

        pr = client.get("/api/v1/presets")
        assert pr.status_code == 200
        assert len(pr.json()["presets"]) == 4

        tok = client.post(
            "/api/v1/tokenize",
            json={
                "text": "def f(): return '你好 🚀'",
                "tokenizer_mode": "gpt4_cl100k",
                "allowed_special": "none_raise",
                "verify_upstream_parity": True,
            },
        )
        assert tok.status_code == 200
        tj = tok.json()
        assert tj["upstream_parity"] is True
        assert tj["decoded_exact_match"] is True
        assert tj["token_count"] > 0

        # Disallowed special token returns structured 400 without traceback
        bad = client.post(
            "/api/v1/tokenize",
            json={"text": "x <|endoftext|>", "allowed_special": "none_raise"},
        )
        assert bad.status_code == 400
        assert bad.json()["error_code"] == "SPECIAL_TOKEN_DISALLOWED"

        # Oversized payload triggers HTTP 413
        big = client.post("/api/v1/tokenize", json={"text": "a" * 5000})
        assert big.status_code == 413
        assert big.json()["error_code"] == "PAYLOAD_TOO_LARGE"

        # Streaming decode proves zero FFFD vs upstream > 0
        sd = client.post(
            "/api/v1/stream-decode",
            json={"text": "你好世界 🚀👩‍🚀"},
        )
        assert sd.status_code == 200
        sj = sd.json()
        assert sj["upstream_fffd_count"] > 0
        assert sj["enhanced_fffd_count"] == 0
        assert sj["roundtrip_exact"] is True

        # Training duel parity check
        tr = client.post(
            "/api/v1/train-compare",
            json={"corpus": "aaabdaaabac xyz aaabbbccc " * 20, "vocab_size": 272},
        )
        assert tr.status_code == 200
        trj = tr.json()
        assert trj["merges_exact_equal"] is True
        assert trj["vocab_exact_equal"] is True

        # Security check
        sec = client.post(
            "/api/v1/security/check",
            json={"text": "prompt <|endoftext|>", "mode": "none_raise"},
        )
        assert sec.status_code == 200
        assert sec.json()["allowed"] is False

        bm = client.get("/api/v1/benchmarks")
        assert bm.status_code == 200
        assert "available" in bm.json()

    openapi_path = (
        Path(__file__).resolve().parents[2] / "backend" / "docs" / "openapi.json"
    )
    assert openapi_path.read_bytes() == (
        json.dumps(app.openapi(), indent=2) + "\n"
    ).encode("utf-8")


def test_strict_request_limits_and_error_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(StudioSettings(max_input_bytes=1024))
    with TestClient(app, raise_server_exceptions=False) as client:
        for route, field in (
            ("tokenize", "text"),
            ("stream-decode", "text"),
            ("security/check", "text"),
            ("train-compare", "corpus"),
        ):
            response = client.post(f"/api/v1/{route}", json={field: "字" * 342})
            assert response.status_code == 413
            assert response.json()["error_code"] == "PAYLOAD_TOO_LARGE"

        boundary = client.post("/api/v1/tokenize", json={"text": "é" * 512})
        assert boundary.status_code == 200
        assert boundary.json()["byte_count"] == 1024

        invalid = client.post(
            "/api/v1/tokenize",
            json={"text": "test", "example-marker": "private-looking-example"},
        )
        assert invalid.status_code == 422
        assert invalid.json() == {
            "error_code": "VALIDATION_ERROR",
            "detail": [
                {
                    "loc": ["body", "field"],
                    "type": "extra_forbidden",
                    "msg": "Unexpected field",
                }
            ],
        }
        strict = client.post(
            "/api/v1/tokenize", json={"text": "test", "verify_upstream_parity": "true"}
        )
        assert strict.status_code == 422
        invalid_special = client.post(
            "/api/v1/security/check",
            json={"text": "test", "custom_specials": [""]},
        )
        assert invalid_special.status_code == 422
        infeasible = client.post(
            "/api/v1/train-compare",
            json={"corpus": "aaaaaaaa", "vocab_size": 1024},
        )
        assert infeasible.status_code == 400
        assert infeasible.json()["error_code"] == "INSUFFICIENT_PAIRS"

        def fail(_engine: StudioEngine) -> dict[str, object]:
            raise RuntimeError("private-looking-example")

        monkeypatch.setattr(StudioEngine, "read_benchmarks", fail)
        failed = client.get("/api/v1/benchmarks")
        assert failed.status_code == 500
        assert failed.json() == {
            "detail": "Internal tokenizer engine error",
            "error_code": "INTERNAL_ERROR",
        }


@pytest.mark.asyncio
async def test_streamed_json_body_limit_covers_absent_content_length() -> None:
    app = create_app(StudioSettings(max_input_bytes=1024))

    async def chunks() -> AsyncIterator[bytes]:
        yield b'{"text":"example"}'
        for _ in range(6):
            yield b" " * 2048

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/api/v1/tokenize",
            content=chunks(),
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 413
    assert response.json()["error_code"] == "PAYLOAD_TOO_LARGE"


def test_cors_is_an_exact_allowlist() -> None:
    for malformed in ("*", "null", "https://*.example.org", "http://localhost:5173/"):
        with pytest.raises(ValidationError):
            StudioSettings(cors_origins=malformed)

    with TestClient(create_app(StudioSettings())) as client:
        headers = {"Access-Control-Request-Method": "POST"}
        allowed = client.options(
            "/api/v1/tokenize",
            headers={**headers, "Origin": "http://localhost:5173"},
        )
        assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert "access-control-allow-credentials" not in allowed.headers

        denied = client.options(
            "/api/v1/tokenize",
            headers={**headers, "Origin": "https://example.invalid"},
        )
        assert denied.status_code == 400
        assert "access-control-allow-origin" not in denied.headers


def test_stream_input_bounds_flush_and_request_cache_isolation() -> None:
    with TestClient(create_app(StudioSettings(max_input_bytes=1024))) as client:
        body = {"text": "example example example example"}
        first = client.post("/api/v1/tokenize", json=body).json()
        second = client.post("/api/v1/tokenize", json=body).json()
        assert first["cache_hits"] == second["cache_hits"] > 0
        assert first["cache_misses"] == second["cache_misses"] > 0

        path = "/api/v1/stream-decode"
        assert (
            client.post(path, json={"text": "a", "token_ids": [97]}).status_code == 400
        )
        assert client.post(path, json={"token_ids": [0] * 10_001}).status_code == 422
        assert client.post(path, json={"token_ids": [0] * 1025}).status_code == 413
        assert client.post(path, json={"token_ids": [200000]}).status_code == 400

        result = client.post(
            path, json={"tokenizer_mode": "basic_byte", "token_ids": [240, 159]}
        )
        assert result.status_code == 200
        assert result.json()["flush_text"] == "\ufffd"
        assert result.json()["final_text"] == "\ufffd"
        assert result.json()["enhanced_fffd_count"] == 1
        assert result.json()["steps"][-1]["pending_bytes_hex"] == "f0 9f"
