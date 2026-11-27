import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import {
  Activity, BarChart3, Check, ChevronDown, Copy, Moon, Pause, Play, RotateCcw,
  ShieldAlert, SlidersHorizontal, Sparkles, StepForward, Sun, Trash2, X, Zap,
} from "lucide-react";
import { requestErrorMessage, studioApi } from "./api";
import type {
  AllowedSpecialMode, PresetSample, StreamDecodeResponse, TokenizeResponse, TokenizerMode,
} from "./api";
import { BenchmarkPanel } from "./BenchmarkPanel";
import { Disclosure, InlineError, NumberReadout, PolicyOptions } from "./controls";
import { useColorScheme } from "./hooks/useColorScheme";
import { readStreamPreview, sliceByCodepoints } from "./inspection";
import { SecurityPanel, TrainPanel } from "./RunPanels";

const TABS = [
  { id: "inspect", label: "Inspect & Stream", icon: Sparkles },
  { id: "train", label: "Train", icon: Zap },
  { id: "security", label: "Security", icon: ShieldAlert },
  { id: "benchmarks", label: "Benchmarks", icon: BarChart3 },
] as const;
type TabId = (typeof TABS)[number]["id"];

type EditorInput = {
  text: string;
  mode: TokenizerMode;
  policy: AllowedSpecialMode;
  verify: boolean;
  presetId: string | null;
  immediate: boolean;
};

const INITIAL_EDITOR: EditorInput = {
  text: "", mode: "gpt4_cl100k", policy: "none_raise", verify: true,
  presetId: null, immediate: true,
};

type Analysis = {
  input: EditorInput;
  tokens: TokenizeResponse | null;
  stream: StreamDecodeResponse | null;
  error: string | null;
};

export default function App() {
  const { renderedScheme, toggleScheme } = useColorScheme();
  const [activeTab, setActiveTab] = useState<TabId>("inspect");
  const [health, setHealth] = useState<"connecting" | "ready" | "offline">("connecting");
  const [presets, setPresets] = useState<PresetSample[]>([]);
  const [presetsError, setPresetsError] = useState<string | null>(null);
  const [bootAttempt, setBootAttempt] = useState(0);
  const navRef = useRef<HTMLElement | null>(null);
  const tabRefs = useRef<Partial<Record<TabId, HTMLButtonElement>>>({});
  const [glider, setGlider] = useState<{ x: number; y: number; width: number; height: number } | null>(null);

  const [editor, setEditor] = useState(INITIAL_EDITOR);
  const editorRef = useRef<HTMLTextAreaElement | null>(null);
  const editorTouched = useRef(false);
  const [showOptions, setShowOptions] = useState(false);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [inspector, setInspector] = useState<{ index: number; open: boolean } | null>(null);
  const mirrorRef = useRef<HTMLDivElement | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const clearRef = useRef<HTMLButtonElement | null>(null);
  const [undoEditor, setUndoEditor] = useState<EditorInput | null>(null);
  const [copyStatus, setCopyStatus] = useState<"idle" | "copied" | "failed">("idle");
  const copyTimer = useRef<number | undefined>(undefined);
  const copyGeneration = useRef(0);

  const [streamCursor, setStreamCursor] = useState(0);
  const [streamPlaying, setStreamPlaying] = useState(false);
  const naiveOutput = useRef<HTMLDivElement | null>(null);
  const bufferedOutput = useRef<HTMLDivElement | null>(null);

  const syncGlider = useCallback(() => {
    const tab = tabRefs.current[activeTab];
    if (tab) {
      setGlider({ x: tab.offsetLeft, y: tab.offsetTop, width: tab.offsetWidth, height: tab.offsetHeight });
    }
  }, [activeTab]);

  useLayoutEffect(() => { syncGlider(); }, [syncGlider]);

  useEffect(() => {
    if (!navRef.current) return;
    const observer = new ResizeObserver(syncGlider);
    observer.observe(navRef.current);
    return () => observer.disconnect();
  }, [syncGlider]);

  useEffect(() => {
    const controller = new AbortController();
    void studioApi.getHealth(controller.signal).then(
      () => { if (!controller.signal.aborted) setHealth("ready"); },
      () => { if (!controller.signal.aborted) setHealth("offline"); },
    );
    void studioApi.getPresets(controller.signal).then(
      (data) => {
        if (controller.signal.aborted) return;
        setPresets(data.presets);
        const starter = data.presets.find((preset) => preset.preset_id === "multibyte_stream")
          ?? data.presets[0];
        if (starter && !editorTouched.current) {
          setEditor({ ...INITIAL_EDITOR, text: starter.text, mode: starter.tokenizer_mode, presetId: starter.preset_id });
        }
      },
      (error) => {
        if (!controller.signal.aborted) setPresetsError(requestErrorMessage(error, "Could not load presets."));
      },
    );
    return () => controller.abort();
  }, [bootAttempt]);

  useEffect(() => {
    if (!editor.text) return;
    const controller = new AbortController();
    async function update() {
      try {
        const body = {
          text: editor.text,
          tokenizer_mode: editor.mode,
          allowed_special: editor.mode === "gpt4_cl100k" ? editor.policy : "none" as const,
        };
        const [tokens, stream] = await Promise.all([
          studioApi.tokenize({ ...body, verify_upstream_parity: editor.verify }, controller.signal),
          studioApi.streamDecode(body, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setAnalysis({ input: editor, tokens, stream, error: null });
        setStreamCursor(stream.steps.length);
      } catch (error) {
        if (controller.signal.aborted) return;
        setAnalysis({ input: editor, tokens: null, stream: null, error: requestErrorMessage(error, "Could not analyze text.") });
        controller.abort();
      }
    }
    const timer = editor.immediate ? undefined : window.setTimeout(() => { void update(); }, 160);
    if (editor.immediate) void update();
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [editor]);

  useEffect(() => () => window.clearTimeout(copyTimer.current), []);

  const current = analysis?.input === editor ? analysis : null;
  const tokens = current?.tokens;
  const stream = current?.stream ?? null;
  const streamSteps = stream?.steps.length ?? 0;
  const loading = editor.text.length > 0 && current === null;
  const preview = useMemo(() => readStreamPreview(stream, streamCursor), [stream, streamCursor]);
  const inspected = inspector ? tokens?.tokens[inspector.index] : null;
  const mirror = useMemo(
    () => inspected ? sliceByCodepoints(editor.text, inspected.char_start, inspected.char_end) : null,
    [editor.text, inspected],
  );

  useEffect(() => {
    if (activeTab !== "inspect" || !streamPlaying || streamCursor >= streamSteps) return;
    const timer = window.setTimeout(() => {
      setStreamCursor(streamCursor + 1);
      if (streamCursor + 1 === streamSteps) setStreamPlaying(false);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [activeTab, streamCursor, streamPlaying, streamSteps]);

  useLayoutEffect(() => {
    for (const pane of [naiveOutput.current, bufferedOutput.current]) {
      if (pane) pane.scrollTop = pane.scrollHeight;
    }
  }, [activeTab, streamCursor, streamSteps]);

  useLayoutEffect(() => {
    if (activeTab !== "inspect" || !inspector?.open) return;
    const source = mirrorRef.current;
    const mark = source?.querySelector("mark");
    if (source && mark) source.scrollTop = Math.max(0, mark.offsetTop - 10);
  }, [activeTab, inspector]);

  const closeInspector = useCallback(() => {
    if (!inspector?.open) return;
    setInspector({ ...inspector, open: false });
    if (document.getElementById("token-inspector")?.contains(document.activeElement)) {
      document.getElementById("token-" + inspector.index)?.focus({ preventScroll: true });
    }
  }, [inspector]);

  const cancelClear = useCallback(() => {
    setConfirmClear(false);
    clearRef.current?.focus({ preventScroll: true });
  }, []);

  useEffect(() => {
    if (activeTab !== "inspect") return;
    const onEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (confirmClear) cancelClear();
      else closeInspector();
    };
    window.addEventListener("keydown", onEscape);
    return () => window.removeEventListener("keydown", onEscape);
  }, [activeTab, cancelClear, closeInspector, confirmClear]);

  function selectTab(tab: TabId) {
    if (tab === activeTab) return;
    setStreamPlaying(false);
    setConfirmClear(false);
    setActiveTab(tab);
  }

  function handleTabKeys(event: KeyboardEvent<HTMLElement>) {
    const index = TABS.findIndex((tab) => tab.id === activeTab);
    const last = TABS.length - 1;
    const destinations: Record<string, number> = {
      ArrowLeft: (index + last) % TABS.length, ArrowRight: (index + 1) % TABS.length,
      Home: 0, End: last,
    };
    const next = destinations[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectTab(TABS[next].id);
    tabRefs.current[TABS[next].id]?.focus();
  }

  function changeEditor(update: Partial<EditorInput>) {
    editorTouched.current = true;
    setEditor((input) => ({ ...input, immediate: true, ...update }));
    setInspector(null);
    setConfirmClear(false);
    setUndoEditor(null);
    setStreamPlaying(false);
    setStreamCursor(0);
    copyGeneration.current += 1;
    window.clearTimeout(copyTimer.current);
    setCopyStatus("idle");
  }

  function selectPreset(preset: PresetSample) {
    changeEditor({
      mode: preset.tokenizer_mode, text: preset.text, presetId: preset.preset_id,
      policy: "none_raise",
    });
  }

  function clearEditor() {
    if (!confirmClear) {
      setConfirmClear(true);
      return;
    }
    changeEditor({ text: "", presetId: null });
    setUndoEditor(editor);
    editorRef.current?.focus();
  }

  async function copyIds() {
    if (!tokens) return;
    const generation = ++copyGeneration.current;
    try {
      await navigator.clipboard.writeText(JSON.stringify(tokens.tokens.map((token) => token.token_id)));
      if (generation !== copyGeneration.current) return;
      setCopyStatus("copied");
      window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopyStatus("idle"), 1600);
    } catch {
      if (generation === copyGeneration.current) setCopyStatus("failed");
    }
  }

  function playOrPause() {
    if (streamPlaying) {
      setStreamPlaying(false);
      return;
    }
    if (streamCursor >= streamSteps) setStreamCursor(0);
    setStreamPlaying(true);
  }

  const parity = tokens?.upstream_parity;
  const parityLabel = parity === true ? "Exact match" : parity === false ? "Mismatch" : "Not checked";
  return (
    <main className="studio-shell">
      <header className="topbar">
        <div className="brand-wrap">
          <h1 className="brand-title">minbpe-fast-studio</h1>
          <p className="brand-sub">Explore BPE tokens and UTF-8 streaming</p>
        </div>
        <div className="topbar-right">
          <span className={"pill " + (health === "ready" ? "pill-ok" : "pill-warn")} role="status">
            <Activity size={13} aria-hidden="true" />
            {health === "ready" ? "Connected" : health === "offline" ? "Service offline" : "Connecting"}
          </span>
          <button type="button" className="theme-toggle" onClick={toggleScheme}
            aria-label={renderedScheme === "dark" ? "Switch to light mode" : "Switch to dark mode"}>
            <span className="icon-swap" data-swapped={renderedScheme === "dark"} aria-hidden="true">
              <Moon size={14} /><Sun size={14} />
            </span>
            {renderedScheme === "dark" ? "Light" : "Dark"}
          </button>
        </div>
      </header>

      <nav className="segmented-wrap" ref={navRef} role="tablist"
        aria-label="Studio views" onKeyDown={handleTabKeys}>
        {glider && (
          <span className="segmented-glider" aria-hidden="true" style={{
            width: glider.width, height: glider.height,
            transform: "translateX(" + glider.x + "px) translateY(" + glider.y + "px)",
          }} />
        )}
        {TABS.map(({ id, label, icon: Icon }) => (
          <button key={id} id={"tab-" + id} ref={(node) => { if (node) tabRefs.current[id] = node; }}
            type="button" className="seg-tab" role="tab" aria-selected={activeTab === id}
            aria-controls={"panel-" + id} tabIndex={activeTab === id ? 0 : -1} onClick={() => selectTab(id)}>
            <Icon size={15} aria-hidden="true" /> {label}
          </button>
        ))}
      </nav>

      <section id="panel-inspect" className="tab-stage" role="tabpanel" aria-labelledby="tab-inspect"
        hidden={activeTab !== "inspect"} tabIndex={0}>
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Tokens</div>
            <div className="kpi-value"><NumberReadout value={tokens?.token_count ?? 0} /></div>
            <div className="kpi-sub">{loading ? "Updating…" : (tokens?.char_count ?? 0) + " codepoints"}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">UTF-8 bytes</div>
            <div className="kpi-value"><NumberReadout value={tokens?.byte_count ?? 0} /></div>
            <div className="kpi-sub"><NumberReadout value={tokens?.compression_ratio ?? 0} decimals={2} /> bytes/token</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Encoding time</div>
            <div className="kpi-value">{tokens ? tokens.elapsed_ms.toFixed(2) + " ms" : "—"}</div>
            <div className="kpi-sub">{tokens?.cache_hits ?? 0} cache hits · {tokens?.cache_misses ?? 0} misses</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Upstream GPT-4 parity</div>
            <div className="kpi-value kpi-badge">
              <span className={"pill " + (parity === true ? "pill-ok" : parity === false ? "pill-err" : "")}>{parityLabel}</span>
            </div>
            <div className="kpi-sub">{tokens ? (tokens.decoded_exact_match ? "Exact round trip" : "Round trip differs") : " "}</div>
          </div>
        </div>

        <section className="card card-spacing" aria-label="Live text">
          <div className="card-title-row">
            <h2 className="card-title"><label htmlFor="studio-editor">Text to tokenize</label></h2>
            <div className="actions">
              <button type="button" className="btn" aria-expanded={showOptions} aria-controls="editor-options"
                onClick={() => setShowOptions(!showOptions)}>
                <SlidersHorizontal size={14} /> Options <ChevronDown className="disclosure-arrow" size={14} />
              </button>
              <button type="button" className="btn copy-button" disabled={!tokens?.token_count} onClick={() => void copyIds()}>
                <span className="icon-swap" data-swapped={copyStatus === "copied"} aria-hidden="true">
                  <Copy size={14} /><Check size={14} />
                </span>
                {copyStatus === "copied" ? "IDs copied" : "Copy IDs"}
              </button>
              <button type="button" className={"btn " + (confirmClear ? "btn-danger-ghost" : "")}
                disabled={!editor.text} onClick={clearEditor} ref={clearRef}>
                <Trash2 size={14} /> {confirmClear ? "Confirm Clear" : "Clear"}
              </button>
              {confirmClear && <button type="button" className="btn" onClick={cancelClear}>Cancel</button>}
            </div>
          </div>
          <InlineError message={presetsError} onRetry={() => {
            setPresetsError(null);
            setHealth("connecting");
            setBootAttempt((attempt) => attempt + 1);
          }} />
          <div className="chip-row" aria-label="Text presets">
            {presets.map((preset) => (
              <button key={preset.preset_id} type="button" className="chip"
                aria-pressed={editor.presetId === preset.preset_id}
                title={preset.tagline} onClick={() => selectPreset(preset)}>{preset.label}</button>
            ))}
          </div>
          <textarea id="studio-editor" className="editor-area" ref={editorRef} value={editor.text}
            placeholder="Type, paste, or choose a sample" onChange={(event) => {
              changeEditor({ text: event.target.value, presetId: null, immediate: false });
            }} />
          <InlineError message={current?.error ?? null} />
          <InlineError message={copyStatus === "failed" ? "Clipboard access is unavailable." : null}
            onDismiss={() => setCopyStatus("idle")} />
          {undoEditor && (
            <div className="toast-bar" role="status">
              Text cleared
              <button type="button" className="btn" onClick={() => {
                changeEditor({ ...undoEditor, immediate: true });
                editorRef.current?.focus();
              }}>Undo Clear</button>
            </div>
          )}
          <Disclosure id="editor-options" open={showOptions}>
            <div className="form-row">
              <div className="field">
                <label htmlFor="tok-mode-select">Encoder</label>
                <select id="tok-mode-select" value={editor.mode}
                  onChange={(event) => changeEditor({ mode: event.target.value as TokenizerMode, presetId: null })}>
                  <option value="gpt4_cl100k">GPT-4 (cl100k_base)</option>
                  <option value="fast_bpe_sample">Trained regex BPE</option>
                  <option value="basic_byte">Basic byte BPE</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="special-rule-select">Special-token policy</label>
                <select id="special-rule-select" value={editor.mode === "gpt4_cl100k" ? editor.policy : "none"}
                  disabled={editor.mode !== "gpt4_cl100k"}
                  onChange={(event) => changeEditor({ policy: event.target.value as AllowedSpecialMode })}>
                  <PolicyOptions />
                </select>
              </div>
              <div className="field checkbox-field">
                <label>
                  <input type="checkbox" checked={editor.mode === "gpt4_cl100k" && editor.verify}
                    disabled={editor.mode !== "gpt4_cl100k"}
                    onChange={(event) => changeEditor({ verify: event.target.checked })} />
                  Check parity with minbpe
                </label>
              </div>
            </div>
          </Disclosure>
        </section>

        <section className="card card-spacing" aria-busy={loading}>
          <h2 className="card-title section-title">Token ribbon</h2>
          {tokens?.tokens.length ? (
            <>
              <div className="token-ribbon" role="group" aria-label="Encoded tokens">
                {tokens.tokens.slice(0, 200).map((token) => (
                  <button id={"token-" + token.index} key={token.index} type="button"
                    className={"tok-chip tok-b" + token.color_bucket}
                    aria-expanded={Boolean(inspector?.open && inspector.index === token.index)}
                    aria-controls="token-inspector"
                    onClick={() => setInspector((previous) => ({
                      index: token.index, open: previous?.index !== token.index || !previous.open,
                    }))}>
                    <span className="tok-label">{token.display_text.replaceAll("\n", "↵").replaceAll(" ", "·") || "∅"}</span>
                    <span className="tok-sub">{token.token_id}{token.is_multibyte_split ? " · split" : ""}</span>
                  </button>
                ))}
              </div>
              {tokens.tokens.length > 200 && <p className="kpi-sub">Showing the first 200 of {tokens.token_count} tokens.</p>}
            </>
          ) : <div className="empty-state">{loading ? "Analyzing text…" : "Token spans will appear here."}</div>}
          <Disclosure id="token-inspector" open={Boolean(inspector?.open && inspected)}>
            {inspected && (
              <div className="inspector-card" role="region" aria-label="Selected token details">
                <div className="card-title-row">
                  <strong>Token {inspected.index + 1} · ID {inspected.token_id}</strong>
                  <button type="button" className="btn" onClick={closeInspector}><X size={14} /> Close inspector</button>
                </div>
                <div className="actions">
                  {inspected.is_special && <span className="pill pill-warn">Special token</span>}
                  {inspected.is_multibyte_split && <span className="pill pill-warn">Partial UTF-8 sequence</span>}
                </div>
                <div className="inspector-meta">
                  <div><div className="kpi-label">UTF-8 hex</div><code>{inspected.utf8_hex}</code></div>
                  <div><div className="kpi-label">Byte span</div><code>[{inspected.byte_start}, {inspected.byte_end})</code></div>
                  <div><div className="kpi-label">Codepoint span</div><code>[{inspected.char_start}, {inspected.char_end})</code></div>
                </div>
                {mirror && (
                  <div className="source-mirror" aria-label="Highlighted source span" ref={mirrorRef}>
                    {mirror[0]}<mark key={inspected.index} className="source-mark">{mirror[1]}</mark>{mirror[2]}
                  </div>
                )}
              </div>
            )}
          </Disclosure>
        </section>

        <section className="card" aria-busy={loading}>
          <div className="card-title-row">
            <h2 className="card-title">UTF-8 stream playback</h2>
            <div className="actions">
              <span className="pill pill-mono">Step {preview.shown} / {preview.previewLength}</span>
              <button type="button" className="btn btn-primary play-button" disabled={!streamSteps} onClick={playOrPause}>
                <span className="icon-swap" data-swapped={streamPlaying} aria-hidden="true">
                  <Play size={14} /><Pause size={14} />
                </span>
                {streamPlaying ? "Pause" : "Play Stream"}
              </button>
              <button type="button" className="btn" disabled={streamPlaying || streamCursor >= streamSteps}
                onClick={() => setStreamCursor(streamCursor + 1)}><StepForward size={14} /> Step</button>
              <button type="button" className="btn" disabled={!streamCursor}
                onClick={() => { setStreamPlaying(false); setStreamCursor(0); }}><RotateCcw size={14} /> Reset</button>
            </div>
          </div>
          {preview.total > preview.previewLength && (
            <p className="kpi-sub">Playback shows the first {preview.previewLength} of {preview.total} tokens.</p>
          )}
          <div className="stream-byte-line">
            {preview.arrivedHex && <code>arrived: 0x{preview.arrivedHex}</code>}
            {preview.pendingHex && <code className="pending-hex">pending: 0x{preview.pendingHex}</code>}
          </div>
          <div className="stream-grid">
            <div className="stream-pane">
              <strong>Per-token decode</strong>
              <span className={"pill pill-mono " + (preview.naiveReplacements ? "pill-err" : "pill-ok")}>
                {preview.naiveReplacements} U+FFFD
              </span>
              <div className="stream-output" aria-label="Per-token decoding output" ref={naiveOutput}>{preview.naive}</div>
            </div>
            <div className="stream-pane">
              <strong>Buffered decode</strong>
              <span className={"pill pill-mono " + (preview.bufferedReplacements ? "pill-err" : "pill-ok")}>
                {preview.bufferedReplacements} U+FFFD
              </span>
              <div className="stream-output" aria-label="Buffered decoding output" ref={bufferedOutput}>{preview.buffered}</div>
            </div>
          </div>
        </section>
      </section>

      <section id="panel-train" className="tab-stage" role="tabpanel" aria-labelledby="tab-train"
        hidden={activeTab !== "train"} tabIndex={0}><TrainPanel /></section>
      <section id="panel-security" className="tab-stage" role="tabpanel" aria-labelledby="tab-security"
        hidden={activeTab !== "security"} tabIndex={0}><SecurityPanel /></section>
      <section id="panel-benchmarks" className="tab-stage" role="tabpanel" aria-labelledby="tab-benchmarks"
        hidden={activeTab !== "benchmarks"} tabIndex={0}><BenchmarkPanel active={activeTab === "benchmarks"} /></section>
    </main>
  );
}
