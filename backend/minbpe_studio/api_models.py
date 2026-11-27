"""Pydantic v2 request and response models matching docs/API_CONTRACT.md."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from minbpe_studio.config import STREAM_MAX_TOKEN_IDS


class ErrorResponse(BaseModel):
    """Uniform structured JSON error payload."""

    detail: str
    error_code: str


class ValidationIssue(BaseModel):
    """Validation feedback with a safe field path."""

    loc: list[str | int]
    type: str
    msg: str


class ValidationErrorResponse(BaseModel):
    """Validation error envelope."""

    detail: list[ValidationIssue]
    error_code: Literal["VALIDATION_ERROR"]


class _RequestModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class HealthResponse(BaseModel):
    """Health endpoint payload."""

    status: Literal["ok"]
    upstream_repo: str
    upstream_commit_sha: str


class MetaResponse(BaseModel):
    """Gateway metadata payload."""

    service: str
    version: str
    upstream_repo: str
    upstream_commit_sha: str
    max_input_bytes: int
    chunk_cache_size: int
    encoders: list[str]


class PresetSampleModel(BaseModel):
    """Single curated starter preset."""

    preset_id: str
    label: str
    tagline: str
    tokenizer_mode: str
    text: str


class PresetsResponse(BaseModel):
    """Presets list wrapper."""

    presets: list[PresetSampleModel]


class TokenizeRequest(_RequestModel):
    """Tokenize request payload."""

    text: str = Field(description="Input text, measured against the configured UTF-8 byte limit.")
    tokenizer_mode: Literal["gpt4_cl100k", "fast_bpe_sample", "basic_byte"] = "gpt4_cl100k"
    allowed_special: Literal["none_raise", "none", "all"] = "none_raise"
    verify_upstream_parity: bool = False


class TokenSpanRecord(BaseModel):
    """Detailed BPE token span record."""

    index: int
    token_id: int
    byte_start: int
    byte_end: int
    char_start: int
    char_end: int
    display_text: str
    utf8_hex: str
    is_special: bool
    is_multibyte_split: bool
    color_bucket: int


class TokenizeResponse(BaseModel):
    """Tokenization result with spans and telemetry."""

    tokenizer_mode: str
    token_count: int
    byte_count: int
    char_count: int
    compression_ratio: float
    elapsed_ms: float
    cache_hits: int
    cache_misses: int
    upstream_parity: bool | None
    decoded_exact_match: bool
    tokens: list[TokenSpanRecord]


class StreamDecodeRequest(_RequestModel):
    """Streaming UTF-8 decode comparison payload."""

    token_ids: list[int] | None = Field(default=None, max_length=STREAM_MAX_TOKEN_IDS)
    text: str | None = Field(default=None, description="Use exactly one of text or token_ids.")
    tokenizer_mode: Literal["gpt4_cl100k", "fast_bpe_sample", "basic_byte"] = "gpt4_cl100k"
    allowed_special: Literal["none_raise", "none", "all"] = "none_raise"


class StreamDecodeStepModel(BaseModel):
    """Single decode step comparing naive vs byte-buffered UTF-8 decoding."""

    step_index: int
    token_id: int
    raw_hex: str
    upstream_chunk: str
    upstream_has_fffd: bool
    upstream_fffd_count: int
    enhanced_chunk: str
    enhanced_fffd_count: int
    pending_bytes_hex: str
    pending_byte_count: int


class StreamDecodeResponse(BaseModel):
    """Streaming decode comparison summary."""

    total_tokens: int
    final_text: str
    flush_text: str = Field(description="Text emitted when the UTF-8 stream ends.")
    upstream_fffd_count: int
    enhanced_fffd_count: int
    roundtrip_exact: bool
    steps: list[StreamDecodeStepModel] = Field(description="Preview of the first 120 tokens.")


class TrainCompareRequest(_RequestModel):
    """BPE training duel payload."""

    corpus: str = Field(min_length=8, description="Training text up to 120,000 UTF-8 bytes.")
    vocab_size: int = Field(default=280, ge=257, le=1024)
    tokenizer_kind: Literal["regex", "basic"] = "regex"


class MergeStepRecord(BaseModel):
    """Learned BPE merge entry."""

    merge_index: int
    pair_left: int
    pair_right: int
    new_id: int
    merged_preview: str


class TrainCompareResponse(BaseModel):
    """BPE training duel outcome."""

    vocab_size: int
    merges_count: int
    corpus_chars: int
    corpus_bytes: int
    upstream_ms: float
    enhanced_ms: float
    speedup_x: float
    merges_exact_equal: bool
    vocab_exact_equal: bool
    sample_merges: list[MergeStepRecord]


class SecurityCheckRequest(_RequestModel):
    """Security diagnostics payload."""

    text: str = Field(description="Input text, measured against the configured UTF-8 byte limit.")
    mode: Literal["none_raise", "none", "all"] = "none_raise"
    custom_specials: list[Annotated[str, Field(min_length=1, max_length=128)]] | None = Field(
        default=None, max_length=32
    )


class SecurityCheckResponse(BaseModel):
    """Security diagnostics outcome."""

    allowed: bool
    error_code: str | None
    detail: str | None
    detected_specials: list[str]
    prefix_shadow_pairs: list[list[str]]
    canonical_token_ids: list[int] | None
    whitespace_run_max: int
    elapsed_ms: float
    python_o_safe: bool


class BenchmarksResponse(BaseModel):
    """External sealed benchmark response."""

    available: bool
    metrics: dict[str, Any] | None = None
