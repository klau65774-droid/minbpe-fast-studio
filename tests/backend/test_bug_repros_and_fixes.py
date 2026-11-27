"""Regression proofs for 5 concrete karpathy/minbpe upstream flaws fixed here."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from minbpe_studio.fast_bpe import FastGPT4Tokenizer, FastRegexTokenizer
from minbpe_studio.stream_decoder import run_stream_decode_comparison
from minbpe_studio.upstream_bridge import UpstreamGPT4Tokenizer, UpstreamRegexTokenizer


def test_bug1_gpt4_special_token_decode_keyerror_fixed() -> None:
    """Upstream GPT4Tokenizer crashes with KeyError on <|endoftext|>; FastGPT4Tokenizer fixes it."""
    up = UpstreamGPT4Tokenizer()
    with pytest.raises(KeyError):
        up.decode([100257])

    fast = FastGPT4Tokenizer()
    assert fast.decode([100257]) == "<|endoftext|>"
    text = "hi <|endoftext|> bye"
    ids = fast.encode(text, allowed_special="all")
    assert fast.decode(ids) == text


def test_bug2_gpt4_save_and_load_roundtrip_fixed(tmp_path: Path) -> None:
    """Upstream GPT4Tokenizer raises NotImplementedError on save/load; FastGPT4Tokenizer works."""
    up = UpstreamGPT4Tokenizer()
    with pytest.raises(NotImplementedError):
        up.save(str(tmp_path / "up"))

    fast = FastGPT4Tokenizer()
    prefix = tmp_path / "gpt4_saved"
    fast.save(str(prefix))
    reloaded = FastGPT4Tokenizer.__new__(FastGPT4Tokenizer)
    FastRegexTokenizer.__init__(reloaded)
    reloaded.load(str(prefix.with_suffix(".gpt4.json")))

    probe = "Hello 🚀 <|endoftext|> world!"
    assert reloaded.encode(probe, allowed_special="all") == fast.encode(
        probe, allowed_special="all"
    )
    assert reloaded.decode(reloaded.encode(probe, allowed_special="all")) == probe

    model = prefix.with_suffix(".gpt4.json")
    original = model.read_text(encoding="utf-8")
    for defect in ("shuffle", "merge", "special"):
        payload = json.loads(original)
        if defect == "shuffle":
            payload["byte_shuffle"][0] = payload["byte_shuffle"][1]
        elif defect == "merge":
            payload["merges"][0] = [999, 999, 256]
        else:
            payload["special_tokens"]["[EXAMPLE]"] = 0
        model.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            reloaded.load(str(model))
        assert reloaded.decode(reloaded.encode(probe, allowed_special="all")) == probe


def test_gpt4_special_clone_keeps_encoding_state_and_has_its_own_cache() -> None:
    source = FastGPT4Tokenizer(chunk_cache_size=64)
    clone = source.clone_with_specials({"[EXAMPLE]": 100500, "[EXAMPLE]_LONG": 100501})
    sample = "🚀 world [EXAMPLE]_LONG <|endoftext|>"
    ids = clone.encode(sample, allowed_special="all")
    assert 100501 in ids and 100500 not in ids
    assert clone.decode(ids) == sample
    assert source.cache_size == 0 and clone.cache_size > 0
    assert "[EXAMPLE]_LONG" not in source.special_tokens
    with pytest.raises(ValueError):
        source.clone_with_specials({"[EXAMPLE]": 0})


def test_bug3_none_raise_is_immune_to_python_minus_o() -> None:
    """Upstream uses assert (stripped by python -O); FastGPT4Tokenizer raises runtime error."""
    repo_root = Path(__file__).resolve().parents[2]
    script = (
        "import sys\n"
        "sys.path.insert(0, r'backend')\n"
        "from minbpe_studio.fast_bpe import FastGPT4Tokenizer, SpecialTokenDisallowedError\n"
        "tok = FastGPT4Tokenizer()\n"
        "try:\n"
        "    tok.encode('evil <|endoftext|>', allowed_special='none_raise')\n"
        "except SpecialTokenDisallowedError:\n"
        "    print('SAFE_RAISED')\n"
        "else:\n"
        "    raise SystemExit(1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SAFE_RAISED" in proc.stdout


def test_bug4_prefix_shadowing_special_tokens_fixed() -> None:
    """Shorter prefix special token [SYS] must never shadow [SYS]_ADMIN."""
    specials = {"[SYS]": 300, "[SYS]_ADMIN": 301}
    probe = "[SYS]_ADMIN hello [SYS]"

    up = UpstreamRegexTokenizer()
    up.register_special_tokens(specials)
    # Upstream joins insertion order without length sort so [SYS] shadows [SYS]_ADMIN!
    assert up.encode(probe, allowed_special="all")[0] == 300

    fast = FastRegexTokenizer()
    fast.register_special_tokens(specials)
    ids = fast.encode(probe, allowed_special="all")
    assert ids[0] == 301
    assert ids[-1] == 300


def test_bug5_streaming_multibyte_utf8_eliminates_fffd() -> None:
    """IncrementalUTF8StreamDecoder emits 0 replacement chars where naive per-token leaks FFFD."""
    fast = FastGPT4Tokenizer()
    sample = "你好世界 🚀👩‍🚀 こんにちは"
    ids = fast.encode(sample, allowed_special="none")
    res = run_stream_decode_comparison(
        token_ids=ids, token_bytes_fn=fast.token_raw_bytes
    )
    assert res["upstream_fffd_count"] > 0
    assert res["enhanced_fffd_count"] == 0
    assert res["final_text"] == sample
    assert res["roundtrip_exact"] is True
