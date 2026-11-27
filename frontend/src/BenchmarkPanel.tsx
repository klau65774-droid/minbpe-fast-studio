import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";
import { requestErrorMessage, studioApi } from "./api";
import type { BenchmarksResponse } from "./api";
import { Disclosure, InlineError } from "./controls";

function metricsSection(metrics: Record<string, unknown>, field: string): Record<string, unknown> {
  const value = metrics[field];
  return value && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function metric(section: Record<string, unknown>, key: string, unit = ""): string {
  const value = section[key];
  return typeof value === "number" || typeof value === "boolean" ? String(value) + unit : "—";
}

function BenchmarkView({ report }: { report: Record<string, unknown> }) {
  const train = metricsSection(report, "tier_1a_train_parity_and_speedup");
  const shakespeare = metricsSection(train, "tinyshakespeare_60kb_v360");
  const requests = metricsSection(train, "requests_models_41kb_v340");
  const encode = metricsSection(report, "tier_1b_encode_parity_and_cache");
  const stream = metricsSection(report, "tier_2_streaming_utf8_multibyte");
  const security = metricsSection(report, "tier_3_security_and_serialization");
  const gates = Object.values(metricsSection(report, "ci_regression_gate"));
  const passed = gates.filter((gate) => gate === true).length;
  const overall = report.overall_pass;
  return (
    <div className="result-enter">
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Regression gates</div>
          <div className="kpi-value kpi-badge">
            <span className={"pill " + (overall === true ? "pill-ok" : overall === false ? "pill-err" : "")}>
              {gates.length ? passed + " / " + gates.length + " passed" : "No gate results"}
            </span>
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Training speedup</div>
          <div className="kpi-value">{metric(shakespeare, "speedup_x", "×")}</div>
          <div className="kpi-sub">TinyShakespeare · 60 KB</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Chunk cache hit rate</div>
          <div className="kpi-value">{metric(encode, "lru_cache_hit_rate_pct", "%")}</div>
          <div className="kpi-sub">TinyShakespeare · 1.1 MB</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Tang Poetry U+FFFD</div>
          <div className="kpi-value">
            {metric(stream, "tang_poetry_upstream_fffd")} → {metric(stream, "tang_poetry_enhanced_fffd")}
          </div>
          <div className="kpi-sub">Per-token → buffered</div>
        </div>
      </div>
      <div className="table-region" role="region" aria-label="Sealed benchmark breakdown" tabIndex={0}>
        <table className="data-table">
          <thead><tr><th>Check</th><th>Upstream</th><th>Studio</th><th>Result</th></tr></thead>
          <tbody>
            <tr>
              <td>TinyShakespeare training</td><td>{metric(shakespeare, "upstream_ms", " ms")}</td>
              <td>{metric(shakespeare, "enhanced_ms", " ms")}</td>
              <td>Identical merges: {metric(shakespeare, "merges_exact_equal")}</td>
            </tr>
            <tr>
              <td>Requests training</td><td>{metric(requests, "upstream_ms", " ms")}</td>
              <td>{metric(requests, "enhanced_ms", " ms")}</td>
              <td>Identical vocabulary: {metric(requests, "vocab_exact_equal")}</td>
            </tr>
            <tr>
              <td>TinyShakespeare encoding</td><td>tiktoken</td>
              <td>{metric(encode, "tinyshakespeare_encode_ms", " ms")}</td>
              <td>Identical token IDs: {metric(encode, "tinyshakespeare_cl100k_exact_equal")}</td>
            </tr>
            <tr>
              <td>Emoji U+FFFD replacements</td><td>{metric(stream, "unicode_emoji_upstream_fffd")}</td>
              <td>{metric(stream, "unicode_emoji_enhanced_fffd")}</td>
              <td>Exact round trip: {metric(stream, "unicode_emoji_roundtrip_exact")}</td>
            </tr>
            <tr>
              <td>Special-token guard</td><td>—</td>
              <td>{metric(security, "adversarial_64kb_ws_latency_ms", " ms")}</td>
              <td>Passed under python -O: {metric(security, "python_minus_o_guard_pass")}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function BenchmarkPanel({ active }: { active: boolean }) {
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    void studioApi.getBenchmarks(controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) {
          setError(null);
          setBenchmarks(data);
        }
      },
      (failure) => {
        if (!controller.signal.aborted) {
          setBenchmarks(null);
          setError(requestErrorMessage(failure, "Could not load benchmarks."));
        }
      },
    );
    return () => controller.abort();
  }, [active, attempt]);

  return (
    <section className="card">
      <div className="card-title-row">
        <h2 className="card-title">Sealed benchmarks</h2>
        {benchmarks?.metrics && (
          <button type="button" className="btn raw-button" aria-expanded={expanded}
            aria-controls="benchmark-json" onClick={() => setExpanded(!expanded)}>
            {expanded ? "Hide Raw JSON" : "Inspect Raw JSON"} <ChevronDown className="disclosure-arrow" size={14} />
          </button>
        )}
      </div>
      <InlineError message={error} onRetry={() => {
        setError(null); setAttempt((count) => count + 1);
      }} />
      {!benchmarks && !error && <p className="kpi-sub" role="status">Loading report…</p>}
      {benchmarks && !benchmarks.available && (
        <p className="kpi-sub">Generate a report with <code>python benchmarks/run_sealed_benchmarks.py</code>.</p>
      )}
      {benchmarks?.metrics && (
        <>
          <BenchmarkView report={benchmarks.metrics} />
          <Disclosure id="benchmark-json" open={expanded}>
            <pre className="code-box" tabIndex={0}>{JSON.stringify(benchmarks.metrics, null, 2)}</pre>
          </Disclosure>
        </>
      )}
    </section>
  );
}
