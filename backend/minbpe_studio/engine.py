"""Core runtime studio service tying fast BPE, streaming decode, training duel, and security."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Literal

from minbpe_studio.config import TRAIN_MAX_INPUT_BYTES, StudioSettings
from minbpe_studio.fast_bpe import FastBasicTokenizer, FastGPT4Tokenizer, FastRegexTokenizer
from minbpe_studio.presets import DEFAULT_TRAINING_CORPUS
from minbpe_studio.security import evaluate_tokenizer_security
from minbpe_studio.stream_decoder import run_stream_decode_comparison
from minbpe_studio.upstream_bridge import (
    UpstreamBasicTokenizer,
    UpstreamGPT4Tokenizer,
    UpstreamRegexTokenizer,
)


class PayloadTooLargeError(ValueError):
    """Raised when input UTF-8 payload exceeds configured max_input_bytes."""


class InvalidInputError(ValueError):
    """Raised for invalid text or token IDs."""


_LIVE_PARITY_MAX_BYTES = 32_768


class StudioEngine:
    """Thread-safe façade powering all API routes."""

    def __init__(self, settings: StudioSettings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self.gpt4 = FastGPT4Tokenizer(chunk_cache_size=settings.chunk_cache_size)
        self.sample_bpe = FastRegexTokenizer(chunk_cache_size=settings.chunk_cache_size)
        self.sample_bpe.train(DEFAULT_TRAINING_CORPUS, vocab_size=310)
        self.basic_bpe = FastBasicTokenizer()
        self.basic_bpe.train("aaabdaaabac " * 20, vocab_size=262)

        self._upstream_gpt4: UpstreamGPT4Tokenizer | None = None

    def _validate_size(self, text: str) -> bytes:
        try:
            raw = text.encode("utf-8")
        except UnicodeEncodeError:
            raise InvalidInputError("Text must contain valid Unicode characters") from None
        if len(raw) > self.settings.max_input_bytes:
            raise PayloadTooLargeError("Input exceeds the configured UTF-8 byte limit")
        return raw

    def _get_encoder(
        self, mode: Literal["gpt4_cl100k", "fast_bpe_sample", "basic_byte"]
    ) -> FastRegexTokenizer | FastBasicTokenizer:
        if mode == "gpt4_cl100k":
            return self.gpt4.clone_with_specials({})
        if mode == "fast_bpe_sample":
            return self.sample_bpe.clone_with_specials({})
        return self.basic_bpe

    def _get_upstream_gpt4(self) -> UpstreamGPT4Tokenizer:
        with self._lock:
            if self._upstream_gpt4 is None:
                self._upstream_gpt4 = UpstreamGPT4Tokenizer()
            return self._upstream_gpt4

    def tokenize(
        self,
        *,
        text: str,
        tokenizer_mode: Literal["gpt4_cl100k", "fast_bpe_sample", "basic_byte"],
        allowed_special: Literal["none_raise", "none", "all"],
        verify_upstream_parity: bool,
    ) -> dict[str, Any]:
        """Tokenize input with byte/char offsets, LRU counters, and optional parity check."""
        raw_bytes = self._validate_size(text)
        enc = self._get_encoder(tokenizer_mode)
        t0 = time.perf_counter_ns()
        offset_items = enc.encode_with_offsets(text, allowed_special=allowed_special)
        elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 4)
        token_ids = [item.token_id for item in offset_items]
        decoded_text = enc.decode(token_ids)

        parity: bool | None = None
        if (
            verify_upstream_parity
            and tokenizer_mode == "gpt4_cl100k"
            and len(raw_bytes) <= _LIVE_PARITY_MAX_BYTES
        ):
            up_ids = self._get_upstream_gpt4().encode(text, allowed_special=allowed_special)
            parity = up_ids == token_ids

        byte_count = len(raw_bytes)
        tok_count = len(token_ids)
        compression = round(byte_count / tok_count, 3) if tok_count > 0 else 0.0
        decoded_ok = decoded_text == text

        return {
            "tokenizer_mode": tokenizer_mode,
            "token_count": tok_count,
            "byte_count": byte_count,
            "char_count": len(text),
            "compression_ratio": compression,
            "elapsed_ms": elapsed_ms,
            "cache_hits": enc.cache_hits,
            "cache_misses": enc.cache_misses,
            "upstream_parity": parity,
            "decoded_exact_match": decoded_ok,
            "tokens": [
                {
                    "index": item.index,
                    "token_id": item.token_id,
                    "byte_start": item.byte_start,
                    "byte_end": item.byte_end,
                    "char_start": item.char_start,
                    "char_end": item.char_end,
                    "display_text": item.display_text,
                    "utf8_hex": item.utf8_hex,
                    "is_special": item.is_special,
                    "is_multibyte_split": item.is_multibyte_split,
                    "color_bucket": item.color_bucket,
                }
                for item in offset_items
            ],
        }

    def stream_decode(
        self,
        *,
        token_ids: list[int] | None,
        text: str | None,
        tokenizer_mode: Literal["gpt4_cl100k", "fast_bpe_sample", "basic_byte"],
        allowed_special: Literal["none_raise", "none", "all"],
    ) -> dict[str, Any]:
        """Compare token-by-token naive decoding vs stateful UTF-8 incremental decoder."""
        enc = self._get_encoder(tokenizer_mode)
        if token_ids is not None and text is None:
            try:
                byte_count = sum(len(enc.token_raw_bytes(token_id)) for token_id in token_ids)
            except ValueError:
                raise InvalidInputError("Token ID is invalid for the selected encoder") from None
            if byte_count > self.settings.max_input_bytes:
                raise PayloadTooLargeError("Token bytes exceed the configured UTF-8 byte limit")
            resolved_ids = token_ids
        elif text is not None and token_ids is None:
            self._validate_size(text)
            resolved_ids = enc.encode(text, allowed_special=allowed_special)
        else:
            raise InvalidInputError("Provide exactly one of text or token_ids")

        result = run_stream_decode_comparison(
            token_ids=resolved_ids,
            token_bytes_fn=enc.token_raw_bytes,
        )
        return {
            "total_tokens": result["total_tokens"],
            "final_text": result["final_text"],
            "flush_text": result["flush_text"],
            "upstream_fffd_count": result["upstream_fffd_count"],
            "enhanced_fffd_count": result["enhanced_fffd_count"],
            "roundtrip_exact": (
                result["final_text"] == text if text is not None else result["roundtrip_exact"]
            ),
            "steps": [
                {
                    "step_index": s.step_index,
                    "token_id": s.token_id,
                    "raw_hex": s.raw_hex,
                    "upstream_chunk": s.upstream_chunk,
                    "upstream_has_fffd": s.upstream_has_fffd,
                    "upstream_fffd_count": s.upstream_fffd_count,
                    "enhanced_chunk": s.enhanced_chunk,
                    "enhanced_fffd_count": s.enhanced_fffd_count,
                    "pending_bytes_hex": s.pending_bytes_hex,
                    "pending_byte_count": s.pending_byte_count,
                }
                for s in result["steps"]
            ],
        }

    def train_compare(
        self,
        *,
        corpus: str,
        vocab_size: int,
        tokenizer_kind: Literal["regex", "basic"],
    ) -> dict[str, Any]:
        """Run side-by-side training duel checking wall-clock speedup and bit-exact merges."""
        raw = self._validate_size(corpus)
        if len(raw) > TRAIN_MAX_INPUT_BYTES:
            raise PayloadTooLargeError("Training input exceeds 120,000 UTF-8 bytes")

        up_tok: Any = (
            UpstreamRegexTokenizer() if tokenizer_kind == "regex" else UpstreamBasicTokenizer()
        )
        fast_tok: FastRegexTokenizer | FastBasicTokenizer = (
            FastRegexTokenizer() if tokenizer_kind == "regex" else FastBasicTokenizer()
        )

        # The optimized trainer identifies infeasible vocab sizes before the baseline runs.
        t_fast0 = time.perf_counter_ns()
        fast_tok.train(corpus, vocab_size)
        fast_ns = time.perf_counter_ns() - t_fast0

        t_up0 = time.perf_counter_ns()
        up_tok.train(corpus, vocab_size)
        upstream_ns = time.perf_counter_ns() - t_up0

        upstream_ms = round(upstream_ns / 1_000_000.0, 4)
        enhanced_ms = round(fast_ns / 1_000_000.0, 4)
        speedup = round(upstream_ns / fast_ns, 2)
        merges_eq = list(up_tok.merges.items()) == list(fast_tok.merges.items())
        vocab = fast_tok.vocab
        vocab_eq = up_tok.vocab == vocab

        sample_merges = [
            {
                "merge_index": idx - 256,
                "pair_left": p0,
                "pair_right": p1,
                "new_id": idx,
                "merged_preview": vocab[idx].decode("utf-8", errors="replace"),
            }
            for (p0, p1), idx in list(fast_tok.merges.items())[:25]
        ]

        return {
            "vocab_size": vocab_size,
            "merges_count": len(fast_tok.merges),
            "corpus_chars": len(corpus),
            "corpus_bytes": len(raw),
            "upstream_ms": upstream_ms,
            "enhanced_ms": enhanced_ms,
            "speedup_x": speedup,
            "merges_exact_equal": merges_eq,
            "vocab_exact_equal": vocab_eq,
            "sample_merges": sample_merges,
        }

    def check_security(
        self,
        *,
        text: str,
        mode: Literal["none_raise", "none", "all"],
        custom_specials: list[str] | None,
    ) -> dict[str, Any]:
        """Run special-token smuggling, prefix-shadowing, and whitespace DoS diagnostics."""
        self._validate_size(text)
        res = evaluate_tokenizer_security(
            tokenizer=self.gpt4,
            text=text,
            mode=mode,
            custom_specials=custom_specials,
        )
        return {
            "allowed": res.allowed,
            "error_code": res.error_code,
            "detail": res.detail,
            "detected_specials": res.detected_specials,
            "prefix_shadow_pairs": res.prefix_shadow_pairs,
            "canonical_token_ids": res.canonical_token_ids,
            "whitespace_run_max": res.whitespace_run_max,
            "elapsed_ms": res.elapsed_ms,
            "python_o_safe": res.python_o_safe,
        }

    def read_benchmarks(self) -> dict[str, Any]:
        """Read external benchmark report verbatim without fabricating metrics."""
        path: Path = self.settings.resolved_metrics_path()
        if not path.is_file():
            return {"available": False, "metrics": None}
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {"available": True, "metrics": raw}
