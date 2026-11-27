import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClientError, studioApi } from "../api";
import type { StreamDecodeResponse } from "../api";
import { readStreamPreview, sliceByCodepoints } from "../inspection";

afterEach(() => vi.unstubAllGlobals());

describe("Frontend-Backend OpenAPI contract & UTF-16 safety", () => {
  it("verifies all frontend API paths exist in backend/docs/openapi.json", () => {
    const openapiPath = resolve(process.cwd(), "../backend/docs/openapi.json");
    const spec = JSON.parse(readFileSync(openapiPath, "utf-8")) as {
      paths: Record<string, unknown>;
    };
    const paths = new Set(Object.keys(spec.paths));
    for (const route of [
      "/health",
      "/api/v1/meta",
      "/api/v1/presets",
      "/api/v1/tokenize",
      "/api/v1/stream-decode",
      "/api/v1/train-compare",
      "/api/v1/security/check",
      "/api/v1/benchmarks",
    ]) {
      expect(paths.has(route)).toBe(true);
    }
  });

  it("aligns codepoint slicing cleanly around 4-byte astral emojis", () => {
    const sample = "Hi 🚀你好👩‍🚀";
    expect(sliceByCodepoints(sample, 3, 4)).toEqual(["Hi ", "🚀", "你好👩‍🚀"]);
    expect(sliceByCodepoints(sample, 4, 5)).toEqual(["Hi 🚀", "你", "好👩‍🚀"]);
    expect(sliceByCodepoints(sample, 6, 9)).toEqual(["Hi 🚀你好", "👩‍🚀", ""]);
  });

  it("constructs ApiClientError with structured error code", () => {
    const err = new ApiClientError("Disallowed token", 400, "SPECIAL_TOKEN_DISALLOWED");
    expect(err.status).toBe(400);
    expect(err.errorCode).toBe("SPECIAL_TOKEN_DISALLOWED");
  });

  it("keeps the HTTP status when a proxy returns an HTML error page", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html>proxy</html>", { status: 502 })));
    await expect(studioApi.getPresets()).rejects.toMatchObject({
      status: 502, errorCode: "HTTP_502", message: "Request failed (HTTP 502).",
    });
  });

  it("shows safe validation feedback and forwards cancellation to fetch", async () => {
    const endpoint = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      detail: [{ loc: ["body", "text"], msg: "Invalid value" }],
      error_code: "VALIDATION_ERROR",
    }), { status: 422 }));
    const controller = new AbortController();
    vi.stubGlobal("fetch", endpoint);
    await expect(studioApi.tokenize({
      text: "", tokenizer_mode: "gpt4_cl100k", allowed_special: "none_raise",
      verify_upstream_parity: false,
    }, controller.signal)).rejects.toMatchObject({
      message: "Invalid value", status: 422, errorCode: "VALIDATION_ERROR",
    });
    expect(endpoint).toHaveBeenCalledWith("/api/v1/tokenize", expect.objectContaining({
      signal: controller.signal,
    }));
  });
});

describe("Stream preview", () => {
  const response: StreamDecodeResponse = {
    total_tokens: 1, final_text: "�", flush_text: "�", roundtrip_exact: true,
    upstream_fffd_count: 1, enhanced_fffd_count: 1,
    steps: [{
      step_index: 0, token_id: 240, raw_hex: "f0", upstream_chunk: "�",
      upstream_has_fffd: true, upstream_fffd_count: 1, enhanced_chunk: "",
      enhanced_fffd_count: 0, pending_bytes_hex: "f0", pending_byte_count: 1,
    }],
  };

  it("shows the EOF replacement only when the complete stream has played", () => {
    expect(readStreamPreview(response, 0).buffered).toBe("");
    expect(readStreamPreview(response, 1)).toMatchObject({
      naive: "�", buffered: "�", pendingHex: "", naiveReplacements: 1, bufferedReplacements: 1,
    });
    expect(readStreamPreview({ ...response, total_tokens: 2 }, 1)).toMatchObject({
      buffered: "", pendingHex: "f0", bufferedReplacements: 0, shown: 1, total: 2,
    });
  });
});
