"""Tests for LRU bounded cache, special-token diagnostics, and pathological inputs."""

from __future__ import annotations

from minbpe_studio.fast_bpe import FastRegexTokenizer
from minbpe_studio.security import evaluate_tokenizer_security


def test_lru_chunk_cache_hits_and_bounded_capacity() -> None:
    """Cache reuses frequent word chunks and enforces max cache size strictly."""
    tok = FastRegexTokenizer(chunk_cache_size=64)
    tok.train("alpha beta gamma " * 20, vocab_size=270)
    tok.encode("alpha " * 200)
    assert tok.cache_hits > 100
    assert tok.cache_size <= 64

    # Flood 200 distinct words
    distinct = " ".join(f"w{i}tok" for i in range(200))
    tok.encode(distinct)
    assert tok.cache_size <= 64


def test_security_check_detects_shadow_and_bounds_whitespace_latency() -> None:
    """Security diagnostics catch prefix shadowing & scan 64KB whitespace rapidly."""
    tok = FastRegexTokenizer()
    tok.train("abc def ghi " * 10, vocab_size=262)

    long_ws = (" " * 400 + "token ") * 150
    res = evaluate_tokenizer_security(
        tokenizer=tok,
        text=long_ws + "[SYS]_ADMIN",
        mode="none_raise",
        custom_specials=["[SYS]", "[SYS]_ADMIN"],
    )
    assert res.allowed is False
    assert res.error_code == "SPECIAL_TOKEN_DISALLOWED"
    assert res.whitespace_run_max >= 400
    assert ["[SYS]", "[SYS]_ADMIN"] in res.prefix_shadow_pairs
    assert res.elapsed_ms < 100.0
