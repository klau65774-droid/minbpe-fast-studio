# API contract

The FastAPI service defaults to loopback. Vite serves the development UI on port 5173 and proxies /api and /health to the backend on port 8000. The OpenAPI 3.1 document is [backend/docs/openapi.json](../backend/docs/openapi.json).

Requests with bodies use JSON with the declared field types. Unknown fields return 422. CORS accepts exact origins from MINBPE_CORS_ORIGINS. The defaults are http://127.0.0.1:5173 and http://localhost:5173. Credentials are disabled. An empty allowlist disables cross-origin access.

## Status and error responses

| HTTP status | Envelope | Meaning |
|---|---|---|
| 400 | {"detail": string, "error_code": string} | A registered special token was rejected, stream input is invalid, or the corpus cannot supply the requested merges |
| 413 | {"detail": string, "error_code": "PAYLOAD_TOO_LARGE"} | The JSON body, UTF-8 input, or expanded stream exceeds its byte limit |
| 422 | {"detail": [{"loc": [...], "type": string, "msg": string}], "error_code": "VALIDATION_ERROR"} | The JSON or its fields failed schema validation |
| 500 | {"detail": "Internal tokenizer engine error", "error_code": "INTERNAL_ERROR"} | The service encountered an unexpected error |

Validation locations contain known field names and list indexes. Responses omit request values and tracebacks. Browser CORS preflight responses are handled by the CORS middleware.

The default input limit is 524,288 UTF-8 bytes. MINBPE_MAX_INPUT_BYTES configures the limit for text and decoded token bytes. Each POST also has a pre-parse JSON body limit that accounts for escaped input and field overhead. The limits are six times the applicable text limit plus 4,096 bytes for /tokenize and /train-compare, 131,072 bytes for /stream-decode, or 65,536 bytes for /security/check.

## Endpoints

### GET /health

Returns status "ok", upstream_repo "karpathy/minbpe", and upstream_commit_sha "1acefe89412b20245db5a22d2a02001e547dc602".

### GET /api/v1/meta

Returns service and version, the pinned upstream repo and commit, the configured input byte limit and chunk-cache capacity, and the supported encoder modes gpt4_cl100k, fast_bpe_sample and basic_byte.

### GET /api/v1/presets

Returns a presets array of sample text, labels, encoder modes and descriptions. The UI uses the CJK and emoji preset on startup.

### POST /api/v1/tokenize

Returns the token IDs and source spans, round-trip status, elapsed encoding time and request-local cache counts. Byte and character offsets are zero-based, half-open intervals. Character offsets count Unicode codepoints and align with JavaScript Array.from(text). Tokens that split a UTF-8 character can share a character span.

The default encoder is gpt4_cl100k. The default allowed_special policy, none_raise, rejects registered special tokens with SPECIAL_TOKEN_DISALLOWED. The none policy encodes their spelling as ordinary text. The all policy recognizes registered tokens, with the longest allowed match first. The pre-trained regex sample and basic byte encoder have no registered special tokens.

Optional verify_upstream_parity compares IDs with the pinned GPT-4 tokenizer for GPT-4 inputs up to 32,768 UTF-8 bytes. upstream_parity is null when the comparison does not run.

### POST /api/v1/stream-decode

Accepts exactly one non-null input, text or token_ids. The token list is limited to 10,000 integers. Invalid IDs for the selected encoder return INVALID_INPUT. The UTF-8 byte limit also applies to the expanded bytes represented by token IDs.

Returns the full buffered final_text, any flush_text from the end of the stream, total token and replacement counts, and up to the first 120 token steps. Each step includes raw bytes, its per-token and buffered text, replacement counts for those two paths, and the pending bytes after that token. Counts record U+FFFD inserted by decoding. Literal U+FFFD input is preserved across token boundaries. A trailing incomplete sequence is replaced at EOF.

For text input, roundtrip_exact compares final_text with the source. For token IDs, it compares incremental decoding with decoding the concatenated bytes using UTF-8 replacement.

### POST /api/v1/train-compare

Compares ordered merges, vocabulary, and local wall-clock training times for the selected regex or basic tokenizer. The corpus must have at least 8 codepoints, and its UTF-8 size is limited to the smaller of the configured input limit and 120,000 bytes. Vocabulary size is an integer from 257 to 1,024 and defaults to 280. If the corpus cannot supply the requested merges, the response is 400 INSUFFICIENT_PAIRS.

### POST /api/v1/security/check

Evaluates the selected special-token policy and reports matching registered tokens, overlapping prefixes, the longest whitespace run, and up to 128 resulting IDs when accepted. A rejected text reports allowed false in a 200 diagnostic response. Optional custom_specials supports up to 32 entries of 1 to 128 codepoints. Built-in special-token IDs retain their registered values.

### GET /api/v1/benchmarks

Reads docs/test_metrics.json. A missing report returns {"available": false, "metrics": null}.
