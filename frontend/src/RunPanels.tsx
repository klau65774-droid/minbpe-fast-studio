import { useMemo, useState } from "react";
import type { CSSProperties } from "react";
import { ShieldAlert, Zap } from "lucide-react";
import { studioApi } from "./api";
import type { AllowedSpecialMode, TrainCompareResponse } from "./api";
import { InlineError, NumberReadout, PolicyOptions } from "./controls";
import { useRequestAction } from "./hooks/useRequestAction";

const DEFAULT_TRAIN_CORPUS = (
  "The tokenizer groups UTF-8 bytes into deterministic subword pairs. " +
  "In Python functions like def encode(text): return ids, frequent keywords compress well. " +
  "中文与 🚀 Emoji 测试流式解码稳定性。\n"
).repeat(60);

const SECURITY_PRESETS = [
  {
    id: "boundary", label: "Special-token probe",
    text: "Example text <|endoftext|>", mode: "none_raise",
  },
  {
    id: "prefix", label: "Overlapping prefixes",
    text: "[SYS]_ADMIN example [SYS]", mode: "all", custom_specials: ["[SYS]", "[SYS]_ADMIN"],
  },
  {
    id: "whitespace", label: "Long whitespace",
    text: " ".repeat(1800) + "example text", mode: "none_raise",
  },
] satisfies Array<{
  id: string; label: string; text: string; mode: AllowedSpecialMode; custom_specials?: string[];
}>;

function TrainingResults({ result }: { result: TrainCompareResponse }) {
  const parity = result.merges_exact_equal && result.vocab_exact_equal;
  const longest = Math.max(result.upstream_ms, result.enhanced_ms);
  return (
    <div className="result-enter">
      <div className="kpi-grid kpi-grid-pair">
        <div className="kpi-card">
          <div className="kpi-label">Upstream time / studio time</div>
          <div className="kpi-value"><NumberReadout value={result.speedup_x} decimals={2} slow />×</div>
          <div className="kpi-sub">{result.upstream_ms} ms → {result.enhanced_ms} ms</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Merge and vocabulary parity</div>
          <div className="kpi-value kpi-badge">
            <span className={"pill " + (parity ? "pill-ok" : "pill-err")}>
              {parity ? "Exact match" : "Mismatch"}
            </span>
          </div>
          <div className="kpi-sub">{result.merges_count} merges learned</div>
        </div>
      </div>
      <section className="card card-spacing">
        <h3 className="card-title">Training time</h3>
        {[
          { label: "Upstream", time: result.upstream_ms, color: "bar-upstream" },
          { label: "Studio", time: result.enhanced_ms, color: "bar-fast" },
        ].map(({ label, time, color }) => (
          <div className="bar-row" key={label}>
            <div className="kpi-sub">{label} · {time} ms</div>
            <div className="bar-track" aria-hidden="true">
              <div className={"bar-fill " + color}
                style={{ "--bar-scale": longest ? time / longest : 0 } as CSSProperties} />
            </div>
          </div>
        ))}
      </section>
      <section className="card">
        <h3 className="card-title section-title">First {result.sample_merges.length} merges</h3>
        <div className="table-region" role="region" aria-label="Learned merges" tabIndex={0}>
          <table className="data-table">
            <thead><tr><th>Step</th><th>Pair IDs</th><th>New ID</th><th>Decoded bytes</th></tr></thead>
            <tbody>
              {result.sample_merges.map((merge) => (
                <tr key={merge.new_id}>
                  <td>{merge.merge_index + 1}</td>
                  <td>({merge.pair_left}, {merge.pair_right})</td>
                  <td>{merge.new_id}</td>
                  <td>{JSON.stringify(merge.merged_preview)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

export function TrainPanel() {
  const [corpus, setCorpus] = useState(DEFAULT_TRAIN_CORPUS);
  const [vocabText, setVocabText] = useState("280");
  const [kind, setKind] = useState<"regex" | "basic">("regex");
  const train = useRequestAction(studioApi.trainCompare, "Could not compare training.");
  const vocab = Number(vocabText);
  const validVocab = Number.isInteger(vocab) && vocab >= 257 && vocab <= 1024;
  const bytes = useMemo(() => new TextEncoder().encode(corpus).length, [corpus]);
  const validCorpus = bytes <= 120_000 && Array.from(corpus.slice(0, 16)).length >= 8;

  return (
    <>
      <form className="card card-spacing" aria-busy={train.pending} onSubmit={(event) => {
        event.preventDefault();
        if (validCorpus && validVocab && !train.pending) void train.run({
          corpus, vocab_size: vocab, tokenizer_kind: kind,
        });
      }}>
        <div className="card-title-row">
          <h2 className="card-title">Compare BPE training</h2>
          <button type="submit" className="btn btn-primary run-button" disabled={train.pending || !validCorpus || !validVocab}>
            <Zap size={14} /> {train.pending ? "Training…" : "Compare training"}
          </button>
        </div>
        <div className="form-row">
          <div className="field">
            <label htmlFor="train-kind-select">Tokenizer</label>
            <select id="train-kind-select" value={kind} onChange={(event) => {
              train.reset(); setKind(event.target.value as "regex" | "basic");
            }}>
              <option value="regex">Regex BPE</option><option value="basic">Basic byte BPE</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="train-vocab-input">Vocabulary size (257–1,024)</label>
            <input id="train-vocab-input" type="number" min={257} max={1024} step={1} required
              aria-invalid={!validVocab} value={vocabText} onChange={(event) => {
                train.reset(); setVocabText(event.target.value);
              }} />
          </div>
        </div>
        <div className="field section-title">
          <label htmlFor="train-corpus-area">Training corpus · {bytes.toLocaleString()} UTF-8 bytes</label>
          <textarea id="train-corpus-area" className="editor-area" rows={4} value={corpus}
            aria-describedby="train-corpus-limit" onChange={(event) => {
              train.reset(); setCorpus(event.target.value);
            }} />
          <p className="kpi-sub" id="train-corpus-limit">8 codepoints minimum · 120,000 bytes maximum</p>
        </div>
        <InlineError message={train.error} />
      </form>
      {train.result && <TrainingResults result={train.result} />}
    </>
  );
}

export function SecurityPanel() {
  const [input, setInput] = useState({
    text: SECURITY_PRESETS[0].text, mode: "none_raise" as AllowedSpecialMode,
    custom_specials: undefined as string[] | undefined,
  });
  const [activeProbe, setActiveProbe] = useState<string | null>(null);
  const security = useRequestAction(studioApi.checkSecurity, "Could not check the special-token policy.");
  const result = security.result;

  function runProbe(preset: (typeof SECURITY_PRESETS)[number]) {
    const next = { text: preset.text, mode: preset.mode, custom_specials: preset.custom_specials };
    setInput(next);
    setActiveProbe(preset.id);
    void security.run(next);
  }

  function edit(update: Partial<typeof input>) {
    security.reset();
    setActiveProbe(null);
    setInput({ ...input, ...update });
  }

  return (
    <>
      <form className="card card-spacing" aria-busy={security.pending} onSubmit={(event) => {
        event.preventDefault();
        if (!security.pending) void security.run(input);
      }}>
        <div className="card-title-row">
          <h2 className="card-title">Special-token policy check</h2>
          <button type="submit" className="btn btn-primary run-button" disabled={security.pending}>
            <ShieldAlert size={14} /> {security.pending ? "Checking…" : "Check input"}
          </button>
        </div>
        <div className="chip-row" aria-label="One-click policy probes">
          {SECURITY_PRESETS.map((preset) => (
            <button key={preset.id} type="button" className="chip" aria-pressed={activeProbe === preset.id}
              onClick={() => runProbe(preset)}>{preset.label}</button>
          ))}
        </div>
        <div className="form-row">
          <div className="field">
            <label htmlFor="sec-mode-select">Special-token policy</label>
            <select id="sec-mode-select" value={input.mode}
              onChange={(event) => edit({ mode: event.target.value as AllowedSpecialMode })}>
              <PolicyOptions diagnostics />
            </select>
          </div>
        </div>
        <div className="field section-title">
          <label htmlFor="sec-text-area">Input to check</label>
          <textarea id="sec-text-area" rows={4} className="editor-area" value={input.text}
            onChange={(event) => edit({ text: event.target.value })} />
        </div>
        <InlineError message={security.error} />
      </form>
      {result && (
        <section className="card result-enter" aria-label="Policy result">
          <div className="card-title-row">
            <span role="status" className={"pill " + (result.allowed ? "pill-ok" : "pill-err")}>
              {result.allowed ? "Accepted by policy" : "Blocked by policy"}
            </span>
            <span className="pill pill-mono">{result.elapsed_ms.toFixed(2)} ms</span>
          </div>
          {result.detail && <p className="kpi-sub">{result.detail}</p>}
          <div className="inspector-meta">
            <div><div className="kpi-label">Detected special tokens</div>
              <code>{result.detected_specials.join(", ") || "None"}</code></div>
            <div><div className="kpi-label">Overlapping prefixes</div>
              <code>{result.prefix_shadow_pairs.map(([short, long]) => short + " → " + long).join(", ") || "None"}</code></div>
            <div><div className="kpi-label">Longest whitespace run</div>
              <code>{result.whitespace_run_max} codepoints</code></div>
          </div>
        </section>
      )}
    </>
  );
}
