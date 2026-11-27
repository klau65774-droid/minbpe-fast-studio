"""FastAPI application for minbpe-fast-studio."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from minbpe_studio.api_models import (
    BenchmarksResponse,
    ErrorResponse,
    HealthResponse,
    MetaResponse,
    PresetSampleModel,
    PresetsResponse,
    SecurityCheckRequest,
    SecurityCheckResponse,
    StreamDecodeRequest,
    StreamDecodeResponse,
    TokenizeRequest,
    TokenizeResponse,
    TrainCompareRequest,
    TrainCompareResponse,
    ValidationErrorResponse,
)
from minbpe_studio.config import TRAIN_MAX_INPUT_BYTES, StudioSettings, get_settings
from minbpe_studio.engine import InvalidInputError, PayloadTooLargeError, StudioEngine
from minbpe_studio.fast_bpe import InsufficientPairsError, SpecialTokenDisallowedError
from minbpe_studio.presets import PRESETS

_UPSTREAM_REPO = "karpathy/minbpe"
_UPSTREAM_COMMIT_SHA = "1acefe89412b20245db5a22d2a02001e547dc602"
_POST_ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Invalid input"},
    413: {"model": ErrorResponse, "description": "Input exceeds a byte limit"},
    422: {"model": ValidationErrorResponse, "description": "Request validation failed"},
}
_VALIDATION_FIELDS = {"body"}.union(
    *(
        model.model_fields
        for model in (
            TokenizeRequest,
            StreamDecodeRequest,
            TrainCompareRequest,
            SecurityCheckRequest,
        )
    )
)
_VALIDATION_MESSAGES = {
    "extra_forbidden": "Unexpected field",
    "json_invalid": "Invalid JSON",
    "missing": "Field is required",
    "string_unicode": "Use valid Unicode characters",
    "string_too_short": "Text is shorter than the permitted minimum",
    "string_too_long": "Text exceeds the permitted length",
    "too_long": "List exceeds the permitted length",
}


def _error(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": detail, "error_code": code})


class _BodyLimitMiddleware:
    """Bound JSON bodies before FastAPI buffers and parses them."""

    def __init__(self, app: ASGIApp, max_input_bytes: int) -> None:
        self.app = app
        # JSON can represent one byte of text as a six-byte escape. Allow room for
        # endpoint-specific fields while enforcing the exact UTF-8 limit separately.
        self.limits = {
            "/api/v1/tokenize": max_input_bytes * 6 + 4096,
            "/api/v1/stream-decode": max_input_bytes * 6 + 131_072,
            "/api/v1/train-compare": min(max_input_bytes, TRAIN_MAX_INPUT_BYTES) * 6 + 4096,
            "/api/v1/security/check": max_input_bytes * 6 + 65_536,
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        root = scope.get("root_path", "")
        if root and path.startswith(root + "/"):
            path = path[len(root) :]
        limit = self.limits.get(path.rstrip("/"))
        if limit is None:
            await self.app(scope, receive, send)
            return

        too_large = _error(413, "PAYLOAD_TOO_LARGE", "Request exceeds the JSON body byte limit")
        for key, value in scope["headers"]:
            if key.lower() == b"content-length" and value.isdigit():
                digits = value.lstrip(b"0") or b"0"
                if len(digits) > len(str(limit)) or int(digits) > limit:
                    await too_large(scope, receive, send)
                    return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(chunk) > limit - len(body):
                await too_large(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def create_app(settings: StudioSettings | None = None) -> FastAPI:
    """Build configured FastAPI studio application."""
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        app_inst.state.engine = StudioEngine(resolved)
        yield

    app = FastAPI(
        title="minbpe-fast-studio",
        version="0.1.0",
        description="BPE training, UTF-8 streaming, and special-token inspection built on minbpe.",
        lifespan=lifespan,
        responses={500: {"model": ErrorResponse, "description": "Internal failure"}},
    )

    app.add_middleware(_BodyLimitMiddleware, max_input_bytes=resolved.max_input_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    def _engine(request: Request) -> StudioEngine:
        return request.app.state.engine  # type: ignore[no-any-return]

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_errors = [
            {
                "loc": [
                    part if isinstance(part, int) or part in _VALIDATION_FIELDS else "field"
                    for part in err.get("loc", ())
                ],
                "type": err["type"],
                "msg": _VALIDATION_MESSAGES.get(err["type"], "Invalid value"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": safe_errors, "error_code": "VALIDATION_ERROR"},
        )

    @app.exception_handler(Exception)
    async def _unhandled_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return _error(500, "INTERNAL_ERROR", "Internal tokenizer engine error")

    @app.exception_handler(HTTPException)
    async def _http_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": HTTPStatus(exc.status_code).phrase, "error_code": "HTTP_ERROR"},
            headers=exc.headers,
        )

    @app.exception_handler(PayloadTooLargeError)
    async def _size_handler(_request: Request, exc: PayloadTooLargeError) -> JSONResponse:
        return _error(413, "PAYLOAD_TOO_LARGE", str(exc))

    @app.exception_handler(InvalidInputError)
    async def _invalid_handler(_request: Request, exc: InvalidInputError) -> JSONResponse:
        return _error(400, "INVALID_INPUT", str(exc))

    @app.exception_handler(SpecialTokenDisallowedError)
    async def _special_handler(_request: Request, exc: SpecialTokenDisallowedError) -> JSONResponse:
        return _error(400, "SPECIAL_TOKEN_DISALLOWED", str(exc))

    @app.exception_handler(InsufficientPairsError)
    async def _pairs_handler(_request: Request, exc: InsufficientPairsError) -> JSONResponse:
        return _error(400, "INSUFFICIENT_PAIRS", str(exc))

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            upstream_repo=_UPSTREAM_REPO,
            upstream_commit_sha=_UPSTREAM_COMMIT_SHA,
        )

    @app.get("/api/v1/meta", response_model=MetaResponse)
    def meta(request: Request) -> MetaResponse:
        eng = _engine(request)
        return MetaResponse(
            service="minbpe-fast-studio",
            version="0.1.0",
            upstream_repo=_UPSTREAM_REPO,
            upstream_commit_sha=_UPSTREAM_COMMIT_SHA,
            max_input_bytes=eng.settings.max_input_bytes,
            chunk_cache_size=eng.settings.chunk_cache_size,
            encoders=["gpt4_cl100k", "fast_bpe_sample", "basic_byte"],
        )

    @app.get("/api/v1/presets", response_model=PresetsResponse)
    def presets() -> PresetsResponse:
        return PresetsResponse(
            presets=[
                PresetSampleModel(
                    preset_id=p.preset_id,
                    label=p.label,
                    tagline=p.tagline,
                    tokenizer_mode=p.tokenizer_mode,
                    text=p.text,
                )
                for p in PRESETS
            ]
        )

    @app.post("/api/v1/tokenize", responses=_POST_ERRORS)
    def tokenize(body: TokenizeRequest, request: Request) -> TokenizeResponse:
        return TokenizeResponse.model_validate(
            _engine(request).tokenize(
                text=body.text,
                tokenizer_mode=body.tokenizer_mode,
                allowed_special=body.allowed_special,
                verify_upstream_parity=body.verify_upstream_parity,
            )
        )

    @app.post("/api/v1/stream-decode", responses=_POST_ERRORS)
    def stream_decode(body: StreamDecodeRequest, request: Request) -> StreamDecodeResponse:
        return StreamDecodeResponse.model_validate(
            _engine(request).stream_decode(
                token_ids=body.token_ids,
                text=body.text,
                tokenizer_mode=body.tokenizer_mode,
                allowed_special=body.allowed_special,
            )
        )

    @app.post("/api/v1/train-compare", responses=_POST_ERRORS)
    def train_compare(body: TrainCompareRequest, request: Request) -> TrainCompareResponse:
        return TrainCompareResponse.model_validate(
            _engine(request).train_compare(
                corpus=body.corpus,
                vocab_size=body.vocab_size,
                tokenizer_kind=body.tokenizer_kind,
            )
        )

    @app.post("/api/v1/security/check", responses=_POST_ERRORS)
    def security_check(body: SecurityCheckRequest, request: Request) -> SecurityCheckResponse:
        return SecurityCheckResponse.model_validate(
            _engine(request).check_security(
                text=body.text,
                mode=body.mode,
                custom_specials=body.custom_specials,
            )
        )

    @app.get("/api/v1/benchmarks", response_model=BenchmarksResponse)
    def benchmarks(request: Request) -> BenchmarksResponse:
        eng = _engine(request)
        return BenchmarksResponse.model_validate(eng.read_benchmarks())

    return app


app = create_app()
