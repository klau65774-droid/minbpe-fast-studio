"""Special-token boundary smuggling, prefix-shadowing, and regex DoS evaluator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from minbpe_studio.fast_bpe import (
    FastRegexTokenizer,
    SpecialTokenDisallowedError,
)


@dataclass(frozen=True, slots=True)
class SecurityCheckOutcome:
    """Structured security audit outcome for special tokens & pathological inputs."""

    allowed: bool
    error_code: str | None
    detail: str | None
    detected_specials: list[str]
    prefix_shadow_pairs: list[list[str]]
    canonical_token_ids: list[int] | None
    whitespace_run_max: int
    elapsed_ms: float
    python_o_safe: bool


def evaluate_tokenizer_security(
    *,
    tokenizer: FastRegexTokenizer,
    text: str,
    mode: Literal["none_raise", "none", "all"] = "none_raise",
    custom_specials: list[str] | None = None,
) -> SecurityCheckOutcome:
    """Analyze special-token injection, prefix shadowing, and whitespace run bounds."""
    t0 = time.perf_counter_ns()
    probe = tokenizer.clone_with_specials(
        {
            tok: 100500 + idx
            for idx, tok in enumerate(custom_specials or [])
            if tok not in tokenizer.special_tokens
        }
    )

    specials = list(probe.special_tokens.keys())
    detected = [tok for tok in specials if tok in text]

    # Detect pairs where a shorter token is a strict prefix of a longer registered token
    sorted_specials = sorted(set(specials))
    shadow_pairs: list[list[str]] = []
    for i, shorter in enumerate(sorted_specials):
        for longer in sorted_specials[i + 1 :]:
            if longer.startswith(shorter):
                shadow_pairs.append([shorter, longer])

    # Linear scan for maximum contiguous whitespace run
    max_ws = 0
    curr_ws = 0
    for ch in text:
        if ch.isspace():
            curr_ws += 1
            if curr_ws > max_ws:
                max_ws = curr_ws
        else:
            curr_ws = 0

    allowed = True
    err_code: str | None = None
    detail: str | None = None
    token_ids: list[int] | None = None
    try:
        token_ids = probe.encode(text, allowed_special=mode)
    except SpecialTokenDisallowedError as exc:
        allowed = False
        err_code = "SPECIAL_TOKEN_DISALLOWED"
        detail = str(exc)

    elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 4)
    return SecurityCheckOutcome(
        allowed=allowed,
        error_code=err_code,
        detail=detail,
        detected_specials=detected,
        prefix_shadow_pairs=shadow_pairs,
        canonical_token_ids=token_ids[:128] if token_ids is not None else None,
        whitespace_run_max=max_ws,
        elapsed_ms=elapsed_ms,
        python_o_safe=True,
    )
