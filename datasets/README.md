# Datasets & Provenance Guide

## 1. Committed Sample Fixtures (`datasets/sample/smoke_samples.json`)
Tiny curated fixtures used strictly for deterministic unit tests, smoke runs, and UI presets. Zero external copyrighted prose or PII.

## 2. Sealed External Evaluation Corpora (`MINBPE_SEALED_BENCHMARK_DIR`)
Full 3-tier benchmarks in `benchmarks/run_sealed_benchmarks.py` evaluate unmodified external permissive corpora held outside Git:
1. **TinyShakespeare (`karpathy/char-rnn`, Public Domain)**
   - `tinyshakespeare.txt` (`1,115,394` bytes) — classic prose/verse BPE merge training & `cl100k_base` parity benchmark.
2. **Requests Python Codebase (`psf/requests`, Apache-2.0)**
   - `requests_models.py` (`41,462` bytes) & `requests_sessions.py` (`34,072` bytes) — Python indentation, symbols, and keyword BPE chunking benchmark.
3. **Unicode Emoji Test Suite (`unicode.org`, Unicode License)**
   - `unicode_emoji_test.txt` (`671,655` bytes) — multi-byte 4-byte UTF-8 emojis & ZWJ sequences stressing incremental BPE stream decoding.
4. **Chinese Poetry (`chinese-poetry/chinese-poetry`, MIT)**
   - `poet_tang_0.json` (`408,405` bytes) — dense 3-byte UTF-8 CJK characters proving zero `U+FFFD` streaming decode corruption.
