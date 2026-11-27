export type TokenizerMode = "gpt4_cl100k" | "fast_bpe_sample" | "basic_byte";
export type AllowedSpecialMode = "none_raise" | "none" | "all";

export interface HealthPayload {
  status: "ok";
  upstream_repo: string;
  upstream_commit_sha: string;
}

export interface MetaPayload {
  service: string;
  version: string;
  upstream_repo: string;
  upstream_commit_sha: string;
  max_input_bytes: number;
  chunk_cache_size: number;
  encoders: string[];
}

export interface PresetSample {
  preset_id: string;
  label: string;
  tagline: string;
  tokenizer_mode: TokenizerMode;
  text: string;
}

export interface TokenSpanRecord {
  index: number;
  token_id: number;
  byte_start: number;
  byte_end: number;
  char_start: number;
  char_end: number;
  display_text: string;
  utf8_hex: string;
  is_special: boolean;
  is_multibyte_split: boolean;
  color_bucket: number;
}

export interface TokenizeResponse {
  tokenizer_mode: string;
  token_count: number;
  byte_count: number;
  char_count: number;
  compression_ratio: number;
  elapsed_ms: number;
  cache_hits: number;
  cache_misses: number;
  upstream_parity: boolean | null;
  decoded_exact_match: boolean;
  tokens: TokenSpanRecord[];
}

export interface StreamDecodeStep {
  step_index: number;
  token_id: number;
  raw_hex: string;
  upstream_chunk: string;
  upstream_has_fffd: boolean;
  upstream_fffd_count: number;
  enhanced_chunk: string;
  enhanced_fffd_count: number;
  pending_bytes_hex: string;
  pending_byte_count: number;
}

export interface StreamDecodeResponse {
  total_tokens: number;
  final_text: string;
  flush_text: string;
  upstream_fffd_count: number;
  enhanced_fffd_count: number;
  roundtrip_exact: boolean;
  steps: StreamDecodeStep[];
}

export interface MergeStepRecord {
  merge_index: number;
  pair_left: number;
  pair_right: number;
  new_id: number;
  merged_preview: string;
}

export interface TrainCompareResponse {
  vocab_size: number;
  merges_count: number;
  corpus_chars: number;
  corpus_bytes: number;
  upstream_ms: number;
  enhanced_ms: number;
  speedup_x: number;
  merges_exact_equal: boolean;
  vocab_exact_equal: boolean;
  sample_merges: MergeStepRecord[];
}

export interface SecurityCheckResponse {
  allowed: boolean;
  error_code: string | null;
  detail: string | null;
  detected_specials: string[];
  prefix_shadow_pairs: string[][];
  canonical_token_ids: number[] | null;
  whitespace_run_max: number;
  elapsed_ms: number;
  python_o_safe: boolean;
}

export interface BenchmarksResponse {
  available: boolean;
  metrics: Record<string, unknown> | null;
}

export class ApiClientError extends Error {
  status: number;
  errorCode: string;

  constructor(message: string, status: number, errorCode = "HTTP_ERROR") {
    super(message);
    this.status = status;
    this.errorCode = errorCode;
  }
}

async function requestJson<T>(
  url: string,
  init?: RequestInit & { signal?: AbortSignal }
): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body) headers.set("Content-Type", "application/json");
  let res: Response;
  try {
    res = await fetch(url, { ...init, headers });
  } catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new ApiClientError("Could not reach the tokenizer service.", 0, "NETWORK_ERROR");
  }
  let parsed: Record<string, unknown> | null = null;
  try {
    const value: unknown = await res.json();
    if (value && typeof value === "object" && !Array.isArray(value)) {
      parsed = value as Record<string, unknown>;
    }
  } catch (error) {
    if (init?.signal?.aborted) throw error;
  }
  if (!res.ok) {
    const issue = Array.isArray(parsed?.detail) ? parsed.detail[0] : null;
    const detail =
      typeof parsed?.detail === "string"
        ? parsed.detail
        : typeof issue?.msg === "string"
          ? issue.msg
          : `Request failed (HTTP ${res.status}).`;
    const code =
      typeof parsed?.error_code === "string" ? parsed.error_code : `HTTP_${res.status}`;
    throw new ApiClientError(detail, res.status, code);
  }
  if (!parsed) {
    throw new ApiClientError("The tokenizer service returned an invalid response.", res.status);
  }
  return parsed as T;
}

export function requestErrorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiClientError ? error.message : fallback;
}

export const studioApi = {
  getHealth: (signal?: AbortSignal): Promise<HealthPayload> =>
    requestJson<HealthPayload>("/health", { signal }),
  getMeta: (signal?: AbortSignal): Promise<MetaPayload> =>
    requestJson<MetaPayload>("/api/v1/meta", { signal }),
  getPresets: (signal?: AbortSignal): Promise<{ presets: PresetSample[] }> =>
    requestJson<{ presets: PresetSample[] }>("/api/v1/presets", { signal }),
  tokenize: (
    body: {
      text: string;
      tokenizer_mode: TokenizerMode;
      allowed_special: AllowedSpecialMode;
      verify_upstream_parity: boolean;
    },
    signal?: AbortSignal
  ): Promise<TokenizeResponse> =>
    requestJson<TokenizeResponse>("/api/v1/tokenize", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  streamDecode: (
    body: {
      text: string;
      tokenizer_mode: TokenizerMode;
      allowed_special: AllowedSpecialMode;
    },
    signal?: AbortSignal
  ): Promise<StreamDecodeResponse> =>
    requestJson<StreamDecodeResponse>("/api/v1/stream-decode", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  trainCompare: (
    body: { corpus: string; vocab_size: number; tokenizer_kind: "regex" | "basic" },
    signal?: AbortSignal
  ): Promise<TrainCompareResponse> =>
    requestJson<TrainCompareResponse>("/api/v1/train-compare", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  checkSecurity: (
    body: {
      text: string;
      mode: AllowedSpecialMode;
      custom_specials?: string[];
    },
    signal?: AbortSignal
  ): Promise<SecurityCheckResponse> =>
    requestJson<SecurityCheckResponse>("/api/v1/security/check", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  getBenchmarks: (signal?: AbortSignal): Promise<BenchmarksResponse> =>
    requestJson<BenchmarksResponse>("/api/v1/benchmarks", { signal }),
};
