"""3-Tier Sealed External Benchmark Harness for minbpe-fast-studio.

Runs 100% locally on CPU against external permissive corpora held outside Git:
- TinyShakespeare (Public Domain)
- psf/requests models.py & sessions.py (Apache-2.0)
- Unicode Emoji Test Suite (Unicode License)
- Chinese Poetry poet.tang.0.json (MIT)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import tiktoken

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from minbpe_studio.fast_bpe import FastGPT4Tokenizer, FastRegexTokenizer
from minbpe_studio.security import evaluate_tokenizer_security
from minbpe_studio.stream_decoder import run_stream_decode_comparison
from minbpe_studio.upstream_bridge import UpstreamGPT4Tokenizer, UpstreamRegexTokenizer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_sealed_dir() -> Path:
    env_dir = os.environ.get("MINBPE_SEALED_BENCHMARK_DIR")
    if env_dir:
        candidate = Path(env_dir)
        return (
            candidate if candidate.is_absolute() else (_REPO_ROOT / candidate).resolve()
        )
    return (_REPO_ROOT.parent / "_sealed_benchmarks" / "minbpe-fast-studio").resolve()


def _benchmark_train_pair(corpus: str, vocab_size: int) -> dict[str, Any]:
    up = UpstreamRegexTokenizer()
    fast = FastRegexTokenizer()

    t_up0 = time.perf_counter_ns()
    up.train(corpus, vocab_size)
    upstream_ns = time.perf_counter_ns() - t_up0

    t_fast0 = time.perf_counter_ns()
    fast.train(corpus, vocab_size)
    enhanced_ns = time.perf_counter_ns() - t_fast0

    return {
        "corpus_bytes": len(corpus.encode("utf-8")),
        "vocab_size": vocab_size,
        "merges_count": len(fast.merges),
        "upstream_ms": round(upstream_ns / 1_000_000.0, 3),
        "enhanced_ms": round(enhanced_ns / 1_000_000.0, 3),
        "speedup_x": round(upstream_ns / enhanced_ns, 2),
        "merges_exact_equal": list(fast.merges.items()) == list(up.merges.items()),
        "vocab_exact_equal": fast.vocab == up.vocab,
    }


def main() -> int:
    sealed_dir = _resolve_sealed_dir()
    required = [
        "tinyshakespeare.txt",
        "requests_models.py",
        "requests_sessions.py",
        "unicode_emoji_test.txt",
        "poet_tang_0.json",
    ]
    missing = [name for name in required if not (sealed_dir / name).is_file()]
    if missing:
        sys.stderr.write(
            f"[FAIL] Missing sealed benchmark corpora ({', '.join(missing)}). "
            "Configure MINBPE_SEALED_BENCHMARK_DIR.\n"
        )
        return 2

    provenance = {
        name: {
            "sha256": _sha256_file(sealed_dir / name),
            "bytes": (sealed_dir / name).stat().st_size,
        }
        for name in required
    }

    shakespeare_full = (sealed_dir / "tinyshakespeare.txt").read_text(encoding="utf-8")
    models_py = (sealed_dir / "requests_models.py").read_text(encoding="utf-8")
    sessions_py = (sealed_dir / "requests_sessions.py").read_text(encoding="utf-8")
    emoji_lines = (
        (sealed_dir / "unicode_emoji_test.txt").read_text(encoding="utf-8").splitlines()
    )
    emoji_sample = "\n".join(
        line for line in emoji_lines[:350] if line and not line.startswith("#")
    )
    poet_raw = (sealed_dir / "poet_tang_0.json").read_text(encoding="utf-8")[:40_000]

    # Tier 1A: Exact Training Parity & Speedup
    tier1a = {
        "tinyshakespeare_60kb_v360": _benchmark_train_pair(
            shakespeare_full[:60_000], 360
        ),
        "requests_models_41kb_v340": _benchmark_train_pair(models_py, 340),
    }

    # Tier 1B: Exact GPT-4 / cl100k_base Encoding Parity, LRU Cache & Speedup
    fast_gpt4 = FastGPT4Tokenizer(chunk_cache_size=16_384)
    cl100k = tiktoken.get_encoding("cl100k_base")
    up_gpt4 = UpstreamGPT4Tokenizer()

    t0 = time.perf_counter_ns()
    shakespeare_ids = fast_gpt4.encode(shakespeare_full, allowed_special="none")
    shakespeare_ns = time.perf_counter_ns() - t0
    tiktoken_shakespeare_ids = cl100k.encode(shakespeare_full)
    cache_hits = fast_gpt4.cache_hits
    total_cache_ops = cache_hits + fast_gpt4.cache_misses

    t_up_enc = time.perf_counter_ns()
    up_sess_ids = up_gpt4.encode(sessions_py, allowed_special="none")
    sessions_up_ns = time.perf_counter_ns() - t_up_enc

    t_fast_enc = time.perf_counter_ns()
    fast_sess_ids = fast_gpt4.encode(sessions_py, allowed_special="none")
    sessions_fast_ns = time.perf_counter_ns() - t_fast_enc

    shakespeare_bytes = len(shakespeare_full.encode("utf-8"))
    tier1b = {
        "tinyshakespeare_full_bytes": shakespeare_bytes,
        "tinyshakespeare_tokens": len(shakespeare_ids),
        "tinyshakespeare_cl100k_exact_equal": shakespeare_ids
        == tiktoken_shakespeare_ids,
        "tinyshakespeare_encode_ms": round(shakespeare_ns / 1_000_000.0, 2),
        "tinyshakespeare_throughput_kb_s": round(
            (shakespeare_bytes / 1024.0) / (shakespeare_ns / 1_000_000_000.0), 1
        ),
        "lru_cache_hits": cache_hits,
        "lru_cache_hit_rate_pct": round(cache_hits / total_cache_ops * 100.0, 2),
        "requests_sessions_exact_upstream": fast_sess_ids == up_sess_ids,
        "requests_sessions_upstream_ms": round(sessions_up_ns / 1_000_000.0, 2),
        "requests_sessions_enhanced_ms": round(sessions_fast_ns / 1_000_000.0, 2),
        "requests_sessions_speedup_x": round(sessions_up_ns / sessions_fast_ns, 2),
    }

    # Tier 2: Stateful Streaming UTF-8 Decode vs Naive Upstream errors='replace'
    emoji_ids = fast_gpt4.encode(emoji_sample, allowed_special="none")
    emoji_stream = run_stream_decode_comparison(
        token_ids=emoji_ids, token_bytes_fn=fast_gpt4.token_raw_bytes
    )
    poet_ids = fast_gpt4.encode(poet_raw, allowed_special="none")
    poet_stream = run_stream_decode_comparison(
        token_ids=poet_ids, token_bytes_fn=fast_gpt4.token_raw_bytes
    )
    tier2 = {
        "unicode_emoji_tokens": emoji_stream["total_tokens"],
        "unicode_emoji_upstream_fffd": emoji_stream["upstream_fffd_count"],
        "unicode_emoji_enhanced_fffd": emoji_stream["enhanced_fffd_count"],
        "unicode_emoji_roundtrip_exact": emoji_stream["final_text"] == emoji_sample,
        "tang_poetry_tokens": poet_stream["total_tokens"],
        "tang_poetry_upstream_fffd": poet_stream["upstream_fffd_count"],
        "tang_poetry_enhanced_fffd": poet_stream["enhanced_fffd_count"],
        "tang_poetry_roundtrip_exact": poet_stream["final_text"] == poet_raw,
    }

    # Tier 3: Security (python -O immunity, prefix shadow, GPT4 decode/save, whitespace DoS)
    python_o_cmd = [
        sys.executable,
        "-O",
        "-c",
        (
            "import sys; sys.path.insert(0, r'backend'); "
            "from minbpe_studio.fast_bpe import FastGPT4Tokenizer, SpecialTokenDisallowedError\n"
            "t = FastGPT4Tokenizer()\n"
            "try:\n"
            "    t.encode('bad <|endoftext|>', 'none_raise')\n"
            "except SpecialTokenDisallowedError:\n"
            "    print('OK')\n"
            "else:\n"
            "    raise SystemExit(1)\n"
        ),
    ]
    proc_o = subprocess.run(
        python_o_cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True, check=False
    )
    special_decode_ok = fast_gpt4.decode([100257]) == "<|endoftext|>"

    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = Path(tmpdir) / "gpt4_bench"
        fast_gpt4.save(str(prefix))
        reloaded = FastGPT4Tokenizer.__new__(FastGPT4Tokenizer)
        FastRegexTokenizer.__init__(reloaded)
        reloaded.load(str(prefix.with_suffix(".gpt4.json")))
        gpt4_save_load_ok = reloaded.encode(
            "Test <|endoftext|> 🚀", allowed_special="all"
        ) == fast_gpt4.encode("Test <|endoftext|> 🚀", allowed_special="all")

    whitespace = " " * 65_536
    specials = ["[SYS]", "[SYS]_ADMIN"]
    sec_res = evaluate_tokenizer_security(
        tokenizer=fast_gpt4,
        text=whitespace + "[SYS]_ADMIN",
        mode="none_raise",
        custom_specials=specials,
    )
    ordinary_ws = evaluate_tokenizer_security(
        tokenizer=fast_gpt4, text=whitespace + "word", mode="none_raise"
    )
    prefix_check = evaluate_tokenizer_security(
        tokenizer=fast_gpt4, text="[SYS]_ADMIN", mode="all", custom_specials=specials
    )

    tier3 = {
        "python_minus_o_guard_pass": proc_o.returncode == 0 and "OK" in proc_o.stdout,
        "gpt4_special_token_decode_pass": special_decode_ok,
        "gpt4_save_load_roundtrip_pass": gpt4_save_load_ok,
        "prefix_shadow_detected": ["[SYS]", "[SYS]_ADMIN"]
        in sec_res.prefix_shadow_pairs,
        "longest_prefix_selected": prefix_check.canonical_token_ids == [100501],
        "adversarial_64kb_ws_blocked": not sec_res.allowed,
        "adversarial_64kb_ws_latency_ms": sec_res.elapsed_ms,
        "ordinary_64kib_ws_encoded": ordinary_ws.allowed
        and ordinary_ws.whitespace_run_max == 65_536,
        "ordinary_64kib_ws_latency_ms": ordinary_ws.elapsed_ms,
    }

    ci_gate = {
        "train_bit_exact_and_faster": (
            tier1a["tinyshakespeare_60kb_v360"]["merges_exact_equal"]
            and tier1a["tinyshakespeare_60kb_v360"]["vocab_exact_equal"]
            and tier1a["requests_models_41kb_v340"]["merges_exact_equal"]
            and tier1a["requests_models_41kb_v340"]["vocab_exact_equal"]
            and tier1a["tinyshakespeare_60kb_v360"]["speedup_x"] > 5.0
        ),
        "cl100k_1mb_bit_exact_and_cached": (
            tier1b["tinyshakespeare_cl100k_exact_equal"]
            and tier1b["requests_sessions_exact_upstream"]
            and tier1b["lru_cache_hit_rate_pct"] > 50.0
        ),
        "streaming_utf8_zero_fffd": (
            tier2["unicode_emoji_upstream_fffd"] > 0
            and tier2["unicode_emoji_enhanced_fffd"] == 0
            and tier2["tang_poetry_upstream_fffd"] > 0
            and tier2["tang_poetry_enhanced_fffd"] == 0
            and tier2["unicode_emoji_roundtrip_exact"]
            and tier2["tang_poetry_roundtrip_exact"]
        ),
        "security_and_serialization_hardened": (
            tier3["python_minus_o_guard_pass"]
            and tier3["gpt4_special_token_decode_pass"]
            and tier3["gpt4_save_load_roundtrip_pass"]
            and tier3["prefix_shadow_detected"]
            and tier3["longest_prefix_selected"]
            and tier3["adversarial_64kb_ws_blocked"]
            and tier3["adversarial_64kb_ws_latency_ms"] < 150.0
            and tier3["ordinary_64kib_ws_encoded"]
            and tier3["ordinary_64kib_ws_latency_ms"] < 150.0
        ),
    }
    overall_pass = all(ci_gate.values())

    report: dict[str, Any] = {
        "schema_version": "1.1.0",
        "overall_pass": overall_pass,
        "input_provenance": provenance,
        "tier_1a_train_parity_and_speedup": tier1a,
        "tier_1b_encode_parity_and_cache": tier1b,
        "tier_2_streaming_utf8_multibyte": tier2,
        "tier_3_security_and_serialization": tier3,
        "ci_regression_gate": ci_gate,
    }

    out_path = _REPO_ROOT / "docs" / "test_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    status = "OK" if overall_pass else "FAIL"
    print(
        f"[{status}] Sealed 3-tier benchmark report written to docs/test_metrics.json "
        f"(overall_pass={overall_pass})"
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
