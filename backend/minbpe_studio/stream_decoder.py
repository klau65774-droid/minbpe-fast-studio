"""Stateful byte-buffered incremental UTF-8 stream decoder eliminating U+FFFD splits."""

from __future__ import annotations

import codecs
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_REPLACEMENT = "\ufffd"
_LITERAL_REPLACEMENT_BYTES = _REPLACEMENT.encode("utf-8")
_PREVIEW_STEPS = 120


@dataclass(frozen=True, slots=True)
class StreamDecodeStepRecord:
    """Single step contrasting naive minbpe decode vs stateful StreamDecoder."""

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


class IncrementalUTF8StreamDecoder:
    """Buffers incomplete leading/continuation UTF-8 bytes across adjacent BPE tokens."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def push_bytes(self, data: bytes) -> tuple[str, bytes]:
        """Feed chunk bytes cleanly and return (newly_decoded_text, buffered_pending_bytes)."""
        text = self._decoder.decode(data, final=False)
        pending, _ = self._decoder.getstate()
        return text, pending

    def flush(self) -> str:
        """Flush any trailing incomplete sequence cleanly at end-of-stream."""
        return self._decoder.decode(b"", final=True)


def run_stream_decode_comparison(
    *,
    token_ids: list[int],
    token_bytes_fn: Callable[[int], bytes],
) -> dict[str, Any]:
    """Compare token-by-token upstream errors='replace' vs stateful IncrementalUTF8StreamDecoder."""
    inc = IncrementalUTF8StreamDecoder()
    steps: list[StreamDecodeStepRecord] = []
    raw_parts: list[bytes] = []
    enhanced_parts: list[str] = []
    upstream_fffd = 0
    enhanced_fffd = 0
    pending = b""

    for idx, tid in enumerate(token_ids):
        raw_bytes = token_bytes_fn(tid)
        raw_parts.append(raw_bytes)
        naive_chunk = raw_bytes.decode("utf-8", errors="replace")
        naive_count = naive_chunk.count(_REPLACEMENT) - raw_bytes.count(_LITERAL_REPLACEMENT_BYTES)
        upstream_fffd += naive_count

        before = pending
        enh_chunk, pending = inc.push_bytes(raw_bytes)
        # A literal replacement character can itself be split across tokens.
        enhanced_count = enh_chunk.count(_REPLACEMENT) - (before + raw_bytes).count(
            _LITERAL_REPLACEMENT_BYTES
        )
        enhanced_fffd += enhanced_count
        enhanced_parts.append(enh_chunk)

        if idx < _PREVIEW_STEPS:
            steps.append(
                StreamDecodeStepRecord(
                    step_index=idx,
                    token_id=tid,
                    raw_hex=raw_bytes.hex(" "),
                    upstream_chunk=naive_chunk,
                    upstream_has_fffd=naive_count > 0,
                    upstream_fffd_count=naive_count,
                    enhanced_chunk=enh_chunk,
                    enhanced_fffd_count=enhanced_count,
                    pending_bytes_hex=pending.hex(" "),
                    pending_byte_count=len(pending),
                )
            )

    tail = inc.flush()
    enhanced_fffd += tail.count(_REPLACEMENT)
    enhanced_parts.append(tail)
    final_enhanced = "".join(enhanced_parts)
    full_bytes = b"".join(raw_parts)
    expected_full = full_bytes.decode("utf-8", errors="replace")

    return {
        "total_tokens": len(token_ids),
        "final_text": final_enhanced,
        "flush_text": tail,
        "upstream_fffd_count": upstream_fffd,
        "enhanced_fffd_count": enhanced_fffd,
        "roundtrip_exact": final_enhanced == expected_full,
        "steps": steps,
    }
