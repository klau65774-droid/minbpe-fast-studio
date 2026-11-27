import type { StreamDecodeResponse } from "./api";

export function sliceByCodepoints(
  source: string, start: number, end: number,
): [string, string, string] {
  const codepoints = Array.from(source);
  const from = Math.max(0, Math.min(start, codepoints.length));
  const to = Math.max(from, Math.min(end, codepoints.length));
  return [
    codepoints.slice(0, from).join(""),
    codepoints.slice(from, to).join(""),
    codepoints.slice(to).join(""),
  ];
}

export function readStreamPreview(data: StreamDecodeResponse | null, cursor: number) {
  const steps = data?.steps.slice(0, cursor) ?? [];
  const last = steps.at(-1);
  const complete = data != null && steps.length === data.total_tokens;
  const tail = complete ? data.flush_text : "";
  return {
    naive: steps.map((step) => step.upstream_chunk).join(""),
    buffered: steps.map((step) => step.enhanced_chunk).join("") + tail,
    pendingHex: complete ? "" : (last?.pending_bytes_hex ?? ""),
    arrivedHex: last?.raw_hex ?? "",
    naiveReplacements: steps.reduce((count, step) => count + step.upstream_fffd_count, 0),
    bufferedReplacements: steps.reduce((count, step) => count + step.enhanced_fffd_count, 0)
      + tail.length,
    shown: steps.length,
    previewLength: data?.steps.length ?? 0,
    total: data?.total_tokens ?? 0,
  };
}
