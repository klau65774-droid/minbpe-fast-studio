"""Tests for UTF-8 byte/codepoint span offsets and stateful streaming decoding."""

from __future__ import annotations

from minbpe_studio.fast_bpe import FastGPT4Tokenizer
from minbpe_studio.stream_decoder import (
    IncrementalUTF8StreamDecoder,
    run_stream_decode_comparison,
)


def test_byte_and_codepoint_offsets_align_with_emoji_and_cjk() -> None:
    """Offsets handle multi-byte UTF-8 glyphs split across multiple tokens accurately."""
    tok = FastGPT4Tokenizer()
    sample = "Hi 🚀你好 world <|endoftext|>!"
    items = tok.encode_with_offsets(sample, allowed_special="all")

    assert items
    assert items[0].byte_start == 0
    assert items[-1].byte_end == len(sample.encode("utf-8"))
    for item in items:
        sliced = sample[item.char_start : item.char_end]
        assert sliced
    assert any(item.is_multibyte_split for item in items)
    assert any(
        item.is_special and item.display_text == "<|endoftext|>" for item in items
    )
    raw = sample.encode("utf-8")
    assert b"".join(bytes.fromhex(item.utf8_hex) for item in items) == raw
    for item in items:
        assert bytes.fromhex(item.utf8_hex) == raw[item.byte_start : item.byte_end]
        assert item.char_start == len(
            raw[: item.byte_start].decode("utf-8", errors="ignore")
        )
        assert item.char_end == len(
            raw[: item.byte_end].decode("utf-8", errors="replace")
        )


def test_incremental_decoder_handles_valid_splits_and_orphan_tail() -> None:
    """StreamDecoder buffers split 4-byte glyphs cleanly and flushes orphan tail safely."""
    dec = IncrementalUTF8StreamDecoder()
    emoji_bytes = "🚀".encode()
    assert len(emoji_bytes) == 4

    out1, pend1 = dec.push_bytes(emoji_bytes[:2])
    assert out1 == ""
    assert len(pend1) == 2

    out2, pend2 = dec.push_bytes(emoji_bytes[2:])
    assert out2 == "🚀"
    assert pend2 == b""

    # Malformed truncated sequence flushes cleanly with replacement only on final EOF
    dec2 = IncrementalUTF8StreamDecoder()
    dec2.push_bytes(b"\xf0\x9f")
    tail = dec2.flush()
    assert "\ufffd" in tail


def test_literal_replacement_character_and_cjk_are_counted_correctly() -> None:
    raw = "字🚀\ufffd".encode("utf-8")
    result = run_stream_decode_comparison(
        token_ids=list(raw), token_bytes_fn=lambda i: bytes([i])
    )
    assert result["final_text"] == "字🚀\ufffd"
    assert result["upstream_fffd_count"] == len(raw)
    assert result["enhanced_fffd_count"] == 0
    assert result["flush_text"] == ""
