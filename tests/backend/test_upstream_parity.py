"""Bit-exact parity verification against verbatim upstream minbpe and tiktoken cl100k_base."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import tiktoken
from minbpe_studio.fast_bpe import (
    FastBasicTokenizer,
    FastGPT4Tokenizer,
    FastRegexTokenizer,
    InsufficientPairsError,
)
from minbpe_studio.presets import DEFAULT_TRAINING_CORPUS
from minbpe_studio.upstream_bridge import (
    UpstreamBasicTokenizer,
    UpstreamGPT4Tokenizer,
    UpstreamRegexTokenizer,
)


def test_training_merges_and_encoding_exact_parity() -> None:
    """FastRegexTokenizer & FastBasicTokenizer match unmodified upstream bit-for-bit."""
    corpus = (
        DEFAULT_TRAINING_CORPUS
        + "\naaabdaaabac xyzaaa bcd aaabbbccc 123456 你好世界 🚀👩‍🚀!" * 5
    )

    up_reg = UpstreamRegexTokenizer()
    up_reg.train(corpus, 296)
    fast_reg = FastRegexTokenizer()
    fast_reg.train(corpus, 296)

    assert fast_reg.merges == up_reg.merges
    assert fast_reg.vocab == up_reg.vocab
    probe = "def f(x): return 'aaabdaaabac 你好 🚀 12345'"
    assert fast_reg.encode(probe) == up_reg.encode(probe)
    assert fast_reg.decode(fast_reg.encode(probe)) == probe

    up_basic = UpstreamBasicTokenizer()
    up_basic.train("aaabdaaabac " * 15, 265)
    fast_basic = FastBasicTokenizer()
    fast_basic.train("aaabdaaabac " * 15, 265)

    assert fast_basic.merges == up_basic.merges
    assert fast_basic.vocab == up_basic.vocab
    assert fast_basic.encode("aaabdaaabac") == up_basic.encode("aaabdaaabac")


@pytest.mark.parametrize(
    "sample",
    [
        "",
        "?",
        "hello world!!!? (안녕하세요!) lol123 😉",
        "def f(a, b=42):\n    return {'你好': [1, 2, 3]}",
        pytest.param(" " * 65_536 + "word", id="64-kib-whitespace"),
        "TAYLORSWIFT",
    ],
)
def test_fast_gpt4_exact_tiktoken_cl100k_parity(sample: str) -> None:
    """FastGPT4Tokenizer matches official tiktoken cl100k_base 100% identically."""
    if sample == "TAYLORSWIFT":
        taylor_path = (
            Path(__file__).resolve().parents[2]
            / "backend"
            / "upstream_baseline"
            / "tests"
            / "taylorswift.txt"
        )
        sample = taylor_path.read_text(encoding="utf-8")[:24_000]

    fast_gpt4 = FastGPT4Tokenizer()
    enc = tiktoken.get_encoding("cl100k_base")
    assert fast_gpt4.encode(sample, allowed_special="all") == enc.encode(
        sample, allowed_special="all"
    )


def test_weighted_ties_overlaps_and_changed_first_occurrences() -> None:
    randomizer = random.Random(241)
    symbols = ("a", "b", "c", " ", "é", "中", "🚀", "\n")
    samples = ["ba ab ba ab", "aaaaaaa", "ba aa ba bc ba aa", "bac bcab", "a" * 2048]
    samples.extend("".join(randomizer.choices(symbols, k=200)) for _ in range(96))
    for text in samples:
        for up, fast in (
            (UpstreamBasicTokenizer(), FastBasicTokenizer()),
            (UpstreamRegexTokenizer(), FastRegexTokenizer()),
        ):
            size = 256 + randomizer.randrange(1, 32)
            try:
                up.train(text, size)
            except ValueError:
                with pytest.raises(InsufficientPairsError):
                    fast.train(text, size)
            else:
                fast.train(text, size)
                assert list(up.merges.items()) == list(fast.merges.items())
                assert up.vocab == fast.vocab
                assert up.encode(text) == fast.encode(text)


def test_all_gpt4_rank_bytes_and_recovered_merges() -> None:
    fast = FastGPT4Tokenizer()
    reference = tiktoken.get_encoding("cl100k_base")
    upstream = UpstreamGPT4Tokenizer()
    assert list(fast.merges.items()) == list(upstream.merges.items())
    assert fast.byte_shuffle == upstream.byte_shuffle
    assert fast.special_tokens == reference._special_tokens
    for raw, rank in reference._mergeable_ranks.items():
        assert fast.token_raw_bytes(rank) == raw
    for token, rank in fast.special_tokens.items():
        assert fast.token_raw_bytes(rank) == token.encode("utf-8")
