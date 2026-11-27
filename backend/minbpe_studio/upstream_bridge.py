"""Isolated bridge importing unmodified karpathy/minbpe upstream_baseline."""

from __future__ import annotations

from upstream_baseline.minbpe import BasicTokenizer as UpstreamBasicTokenizer
from upstream_baseline.minbpe import GPT4Tokenizer as UpstreamGPT4Tokenizer
from upstream_baseline.minbpe import RegexTokenizer as UpstreamRegexTokenizer
from upstream_baseline.minbpe.regex import GPT4_SPLIT_PATTERN

__all__ = [
    "GPT4_SPLIT_PATTERN",
    "UpstreamBasicTokenizer",
    "UpstreamGPT4Tokenizer",
    "UpstreamRegexTokenizer",
]
