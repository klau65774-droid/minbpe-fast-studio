# AGENTS.md — Engineering & Audit Rules

This repository (`minbpe-fast-studio`) builds an O(N log N) bit-exact BPE engine, byte-buffered UTF-8 streaming decoder, special-token smuggling guard, and Apple-grade interactive UI atop `karpathy/minbpe` (MIT).

## Rules
1. **Preserve Upstream Verbatim**: Never modify files under `backend/upstream_baseline/`. Preserve `Copyright (c) 2024 Andrej` in `LICENSE`.
2. **Bit-Exact Parity**: Every merge and token ID produced by `FastRegexTokenizer` and `FastGPT4Tokenizer` must match unmodified `minbpe` and `tiktoken cl100k_base` 100% identically, while adding safe exception handling, serialization, byte/char offsets, and stateful streaming UTF-8 decoding.
3. **Contract & Security**: Keep `docs/API_CONTRACT.md` and `backend/docs/openapi.json` synchronized. Validate payload bounds strictly, enforce safe CORS origins, and never commit secrets, PII, local drive/home paths, or proxy ports.
4. **CPU-Only & Honest Telemetry**: All tests (`ruff`, `mypy --strict`, `pytest`, `benchmarks/run_sealed_benchmarks.py`, `vitest`, `tsc`, `vite build`) run 100% locally on CPU without paid APIs or fabricated fallback metrics.
