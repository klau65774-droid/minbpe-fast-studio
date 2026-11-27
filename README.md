# minbpe-fast-studio

A local workbench for bit-exact BPE training, Unicode token spans, byte-buffered UTF-8 streaming, and special-token policy checks. It builds on [karpathy/minbpe](https://github.com/karpathy/minbpe) and includes a React interface with light and dark themes.

[中文文档](README.zh.md) · [API contract](docs/API_CONTRACT.md) · [Usage guide](docs/USAGE_GUIDE.md) · [Datasets](datasets/README.md) · [Audit and test report](docs/AUDIT_AND_TEST_REPORT.md)

## Engine and workbench

| Upstream behavior | Studio behavior |
| --- | --- |
| Trainers rescan active sequences on each merge | A weighted occurrence index selects the highest frequency and breaks ties by the first active position. Pair bookkeeping costs O(N log N) over the indexed bytes. |
| Chunk encoding repeats work on common chunks and scans sequences after merges | A bounded cache reuses encoded chunks. Long chunks use a linked heap, with a fast path for uniform runs. API requests have separate caches. |
| Independent token decoding inserts U+FFFD when a token splits a Unicode character | The buffered decoder assembles bytes across tokens and flushes trailing incomplete sequences at EOF. The UI compares both outputs. |
| The upstream special-token check uses Python assertions | The studio raises a runtime exception under the rejecting policy and matches allowed special tokens longest-first. |
| The upstream GPT-4 wrapper cannot save or load a model | GPT-4 token bytes decode with their original byte order and include registered special tokens. The studio supports validated JSON model round trips and codepoint offsets. |

The default CJK and emoji sample is analyzed automatically. Open Options to change the encoder and special-token policy. The token inspector shows its corresponding source span. The training and security tabs run comparisons locally. The benchmark tab reads the last generated report.

## Architecture

```mermaid
flowchart LR
  UI["React workbench"] --> API["FastAPI"]
  API --> BPE["BPE training and encoding"]
  API --> SD["Buffered UTF-8 decoding"]
  API --> SEC["Special-token policy"]
  API --> UP["Pinned minbpe parity reference"]
```

## Sealed benchmark results

The table shows one local CPU run against five external files. Results are timed on the audit host. Input names, sizes, SHA-256 digests and gate results are in [test_metrics.json](docs/test_metrics.json).

| Tier | Workload | Measured result | Correctness |
| --- | --- | --- | --- |
| 1A · TinyShakespeare training | 60,000 B · vocabulary 360 · 104 merges | 1510.977 → 21.102 ms · 71.60× | Pass · identical merges and vocabulary |
| 1A · Requests models.py training | 41,462 B · vocabulary 340 · 84 merges | 905.991 → 33.067 ms · 27.40× | Pass · identical merges and vocabulary |
| 1B · Full TinyShakespeare | 1,115,394 B · 301,829 tokens | 1520.63 ms · 716.3 KiB/s · 94.20% cache hits (247,940) | Pass · identical to tiktoken cl100k_base |
| 1B · Requests sessions.py encoding | 34,072 B | 155.66 → 57.98 ms · 2.68× | Pass · identical to upstream GPT-4 |
| 2 · Unicode Emoji preview | 6,834 tokens | 931 → 0 U+FFFD | Pass · exact round trip |
| 2 · Tang Poetry excerpt | 25,707 tokens | 13,839 → 0 U+FFFD | Pass · exact round trip |
| 3 · Special-token guard | 64 KiB of whitespace + registered marker | 7.0414 ms | Pass · marker blocked |
| 3 · Ordinary whitespace | 64 KiB whitespace + word | 50.9742 ms | Pass · encoded |
| 3 · Runtime policy and model | Optimized Python, prefix handling, special decoding, model round trip | — | Pass · all checks passed |

All 4 gates passed. `overall_pass = true`

## Workbench screenshots

| Light desktop · 1440 × 900 | Dark desktop · 1440 × 900 |
| --- | --- |
| ![Inspect and stream](docs/screenshots/01_inspect_light_desktop.png) | ![Training comparison](docs/screenshots/02_train_dark_desktop.png) |
| ![Security policy](docs/screenshots/03_security_dark_desktop.png) | ![Sealed benchmarks](docs/screenshots/04_benchmarks_dark_desktop.png) |

| Tablet · 768 × 900 | Mobile · 375 × 812 |
| --- | --- |
| ![Tablet inspection](docs/screenshots/05_inspect_tablet_768.png) | ![Mobile inspection](docs/screenshots/06_inspect_mobile_375.png) |

## Quickstart

Use Python 3.12 and the Node version supported by your installed frontend tools. The first cl100k_base initialization may fetch tokenizer ranks from the public tiktoken asset host. Supply a populated `TIKTOKEN_CACHE_DIR` for offline startup and tests.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e .\backend[dev]
.\.venv\Scripts\ruff.exe check backend\minbpe_studio backend\scripts tests\backend benchmarks
.\.venv\Scripts\mypy.exe --config-file backend\pyproject.toml backend\minbpe_studio backend\scripts tests\backend benchmarks
.\.venv\Scripts\python.exe -m pytest tests\backend -v
.\.venv\Scripts\python.exe benchmarks\run_sealed_benchmarks.py
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m uvicorn minbpe_studio.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, run the frontend.

```powershell
cd frontend
npm ci
npm test
npm run build
npm audit --registry=https://registry.npmjs.org --json
npm run dev
```

## Attribution

The upstream snapshot and MIT notice are preserved in `backend/upstream_baseline/` at [karpathy/minbpe commit 1acefe8](https://github.com/karpathy/minbpe/tree/1acefe89412b20245db5a22d2a02001e547dc602). The notice contains `Copyright (c) 2024 Andrej`. The project [LICENSE](LICENSE) includes the upstream attribution. [External corpus provenance](datasets/README.md)


The test fixture `backend/upstream_baseline/tests/taylorswift.txt` is a snapshot from English Wikipedia credited to the article's contributors under CC BY-SA 4.0. The snapshot is pinned through the upstream commit. [Taylor Swift article](https://en.wikipedia.org/wiki/Taylor_Swift) · [Contributor history](https://en.wikipedia.org/w/index.php?title=Taylor_Swift&action=history) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
