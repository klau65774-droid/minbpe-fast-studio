"""Bit-exact fast BPE tokenizer engine, byte/char offsets, and hardened serialization."""

from __future__ import annotations

import heapq
import json
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Iterable
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import regex as re
import tiktoken

from minbpe_studio.upstream_bridge import GPT4_SPLIT_PATTERN

AllowedSpecialT = Literal["all", "none", "none_raise"] | set[str]


class SpecialTokenDisallowedError(ValueError):
    """Raised explicitly (never stripped by python -O) when disallowed special tokens appear."""


class InsufficientPairsError(ValueError):
    """Raised when a corpus has too few adjacent pairs for the requested vocab_size."""


@dataclass(frozen=True, slots=True)
class TokenOffsetItem:
    """A BPE token with half-open UTF-8 byte and Unicode codepoint spans."""

    index: int
    token_id: int
    byte_start: int
    byte_end: int
    char_start: int
    char_end: int
    display_text: str
    utf8_hex: str
    is_special: bool
    is_multibyte_split: bool
    color_bucket: int


def _count_pairs(seq: list[int]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for a, b in zip(seq, seq[1:], strict=False):
        pair = (a, b)
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge_seq(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(seq)
    p0, p1 = pair
    while i < n:
        if i + 1 < n and seq[i] == p0 and seq[i + 1] == p1:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def _train_merges(
    words: Iterable[tuple[bytes, int]], num_merges: int
) -> tuple[dict[tuple[int, int], int], dict[int, bytes]]:
    """Track pair frequency and first occurrence in upstream scan order."""
    merges: dict[tuple[int, int], int] = {}
    vocab = {idx: bytes([idx]) for idx in range(256)}
    if num_merges == 0:
        return merges, vocab

    values: list[int] = []
    previous: list[int] = []
    following: list[int] = []
    weights: list[int] = []
    counts: dict[tuple[int, int], int] = {}
    occurrences: dict[tuple[int, int], list[int]] = {}
    for word, weight in words:
        if len(word) < 2:
            continue
        start = len(values)
        end = start + len(word)
        values.extend(word)
        weights.extend([weight] * len(word))
        previous.extend([-1, *range(start, end - 1)])
        following.extend([*range(start + 1, end), -1])
        for left in range(start, end - 1):
            pair = (values[left], values[left + 1])
            counts[pair] = counts.get(pair, 0) + weight
            occurrences.setdefault(pair, []).append(left)

    # The first live position is the upstream insertion order for tied counts.
    candidates = [(-count, occurrences[pair][0], pair) for pair, count in counts.items()]
    heapq.heapify(candidates)

    def is_pair_at(left: int, pair: tuple[int, int]) -> bool:
        right = following[left]
        return right != -1 and values[left] == pair[0] and values[right] == pair[1]

    for idx in range(256, 256 + num_merges):
        while candidates:
            negative_count, first, best = heapq.heappop(candidates)
            if counts.get(best, 0) == -negative_count and is_pair_at(first, best):
                break
        else:
            raise InsufficientPairsError("Not enough adjacent byte pairs for this vocabulary size")

        merges[best] = idx
        vocab[idx] = vocab[best[0]] + vocab[best[1]]
        touched: set[tuple[int, int]] = set()

        # Apply overlapping occurrences left to right, just like upstream merge().
        for left in sorted(occurrences.pop(best)):
            if not is_pair_at(left, best):
                continue
            right = following[left]
            before, after = previous[left], following[right]
            weight = weights[left]

            for edge in (before, right):
                if edge != -1 and following[edge] != -1:
                    pair = (values[edge], values[following[edge]])
                    counts[pair] -= weight
                    touched.add(pair)

            values[left] = idx
            following[right] = -1
            following[left] = after
            if after != -1:
                previous[after] = left

            for edge in (before, left):
                if edge != -1 and following[edge] != -1:
                    pair = (values[edge], values[following[edge]])
                    counts[pair] = counts.get(pair, 0) + weight
                    heapq.heappush(occurrences.setdefault(pair, []), edge)
                    touched.add(pair)

        # A pair of existing IDs cannot be created again once merged.
        counts.pop(best)
        touched.discard(best)
        for pair in touched:
            positions = occurrences[pair]
            if not counts[pair]:
                del occurrences[pair]
                del counts[pair]
                continue
            while not is_pair_at(positions[0], pair):
                heapq.heappop(positions)
            heapq.heappush(candidates, (-counts[pair], positions[0], pair))

    return merges, vocab


def _encode_long_chunk_heap(ids: list[int], merges: dict[tuple[int, int], int]) -> list[int]:
    """O(L log L) doubly-linked heap encoder for long pre-tokenized chunks."""
    n = len(ids)
    if n > 1 and ids.count(ids[0]) == n:
        # Collapse uniform runs until a lower-ranked suffix pair needs the heap.
        repeated = ids[0]
        suffix: list[int] = []
        while n > 1:
            rank = merges.get((repeated, repeated))
            boundary = [repeated, *suffix]
            if rank is None or any(
                merges.get(pair, float("inf")) < rank
                for pair in zip(boundary, boundary[1:], strict=False)
            ):
                break
            if n % 2:
                suffix.insert(0, repeated)
            n //= 2
            repeated = rank
        if not suffix:
            return [repeated] * n
        ids = [repeated] * n + suffix
        n = len(ids)

    prev_node = list(range(-1, n - 1))
    next_node = [i + 1 if i + 1 < n else -1 for i in range(n)]
    alive = [True] * n
    version = [0] * n
    heap: list[tuple[int, int, int, int, int]] = []
    # tuple: (rank, left_idx, right_idx, ver_left, ver_right)
    for i in range(n - 1):
        rank = merges.get((ids[i], ids[i + 1]))
        if rank is not None:
            heapq.heappush(heap, (rank, i, i + 1, 0, 0))

    while heap:
        rank, left, right, vl, vr = heapq.heappop(heap)
        if not alive[left] or not alive[right]:
            continue
        if version[left] != vl or version[right] != vr:
            continue
        if next_node[left] != right:
            continue
        pair = (ids[left], ids[right])
        expected_rank = merges.get(pair)
        if expected_rank != rank:
            continue

        new_id = rank
        ids[left] = new_id
        version[left] += 1
        alive[right] = False
        nxt = next_node[right]
        next_node[left] = nxt
        if nxt != -1:
            prev_node[nxt] = left

        prv = prev_node[left]
        if prv != -1:
            pr = merges.get((ids[prv], new_id))
            if pr is not None:
                heapq.heappush(heap, (pr, prv, left, version[prv], version[left]))
        if nxt != -1:
            nr = merges.get((new_id, ids[nxt]))
            if nr is not None:
                heapq.heappush(heap, (nr, left, nxt, version[left], version[nxt]))

    return [ids[i] for i in range(n) if alive[i]]


class FastBasicTokenizer:
    """Bit-exact O(N log N) byte-level BPE tokenizer matching minbpe.BasicTokenizer."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}
        self.vocab: dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
        self.cache_hits = 0
        self.cache_misses = 0

    def token_raw_bytes(self, idx: int) -> bytes:
        """Return true unshuffled UTF-8 bytes for a token ID."""
        if idx in self.inverse_special_tokens:
            return self.inverse_special_tokens[idx].encode("utf-8")
        if idx in self.vocab:
            return self.vocab[idx]
        raise ValueError(f"invalid token id: {idx}")

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Train with the same first-occurrence tie break as BasicTokenizer."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
        _ = verbose
        self.merges, self.vocab = _train_merges([(text.encode("utf-8"), 1)], vocab_size - 256)

    def encode(self, text: str, allowed_special: AllowedSpecialT = "none_raise") -> list[int]:
        """Encode plain text into byte-level BPE IDs."""
        _ = allowed_special
        raw = list(text.encode("utf-8"))
        if len(raw) <= 48:
            ids = raw
            while len(ids) >= 2:
                stats = _count_pairs(ids)
                pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                ids = _merge_seq(ids, pair, self.merges[pair])
            return ids
        return _encode_long_chunk_heap(raw, self.merges)

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a UTF-8 string."""
        part_bytes = [self.token_raw_bytes(idx) for idx in ids]
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def encode_with_offsets(
        self, text: str, allowed_special: AllowedSpecialT = "none_raise"
    ) -> list[TokenOffsetItem]:
        """Encode text cleanly with exact byte and char offsets for interactive inspection."""
        ids = self.encode(text, allowed_special=allowed_special)
        return _map_ids_to_offsets(
            text=text,
            ids=ids,
            token_bytes_fn=self.token_raw_bytes,
            special_ids=self.inverse_special_tokens,
        )


class FastRegexTokenizer:
    """Bit-exact O(N log N) word-deduplicated BPE tokenizer with hardened specials & cache."""

    def __init__(
        self,
        pattern: str | None = None,
        *,
        chunk_cache_size: int = 16_384,
    ) -> None:
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern = re.compile(self.pattern)
        self.merges: dict[tuple[int, int], int] = {}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}
        self._vocab = {idx: bytes([idx]) for idx in range(256)}
        self._chunk_cache_size = max(64, chunk_cache_size)
        self._chunk_cache: OrderedDict[bytes, tuple[int, ...]] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def cache_size(self) -> int:
        """Return current cached chunk count."""
        return len(self._chunk_cache)

    def _clear_cache(self) -> None:
        self._chunk_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def vocab(self) -> dict[int, bytes]:
        """Vocab with registered special token bytes included."""
        if not self.inverse_special_tokens:
            return self._vocab
        return {
            **self._vocab,
            **{idx: token.encode("utf-8") for idx, token in self.inverse_special_tokens.items()},
        }

    def token_raw_bytes(self, idx: int) -> bytes:
        """Return the bytes of an ordinary or special token."""
        if idx in self.inverse_special_tokens:
            return self.inverse_special_tokens[idx].encode("utf-8")
        if idx in self._vocab:
            return self._vocab[idx]
        raise ValueError(f"invalid token id: {idx}")

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Train with weighted unique chunks in their original first-occurrence order."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
        _ = verbose
        frequencies: dict[bytes, int] = {}
        if vocab_size > 256:
            for chunk in self.compiled_pattern.findall(text):
                raw = chunk.encode("utf-8")
                frequencies[raw] = frequencies.get(raw, 0) + 1

        merges, vocab = _train_merges(frequencies.items(), vocab_size - 256)
        _validate_special_tokens(self.special_tokens, vocab)
        self.merges = merges
        self._vocab = vocab
        self._clear_cache()

    def register_special_tokens(self, special_tokens: dict[str, int]) -> None:
        """Register distinct, nonempty special tokens with unused IDs."""
        _validate_special_tokens(special_tokens, self._vocab)
        self.special_tokens = dict(special_tokens)
        self.inverse_special_tokens = {idx: token for token, idx in self.special_tokens.items()}

    def _encode_chunk(self, text_bytes: bytes) -> list[int]:
        if len(text_bytes) <= 256:
            cached = self._chunk_cache.get(text_bytes)
            if cached is not None:
                self.cache_hits += 1
                self._chunk_cache.move_to_end(text_bytes)
                return list(cached)

        self.cache_misses += 1
        ids = list(text_bytes)
        if len(ids) > 48:
            result = _encode_long_chunk_heap(ids, self.merges)
        else:
            while len(ids) >= 2:
                stats = _count_pairs(ids)
                pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                ids = _merge_seq(ids, pair, self.merges[pair])
            result = ids

        if len(text_bytes) <= 256:
            self._chunk_cache[text_bytes] = tuple(result)
            if len(self._chunk_cache) > self._chunk_cache_size:
                self._chunk_cache.popitem(last=False)
        return result

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode plain text ignoring special tokens."""
        chunks: list[str] = self.compiled_pattern.findall(text)
        ids: list[int] = []
        for chunk in chunks:
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def _resolve_special(self, text: str, allowed_special: AllowedSpecialT) -> dict[str, int]:
        if allowed_special == "all":
            return self.special_tokens
        if allowed_special == "none":
            return {}
        if allowed_special == "none_raise":
            for token in self.special_tokens:
                if token in text:
                    raise SpecialTokenDisallowedError(
                        f"Encountered disallowed special token: {token!r}"
                    )
            return {}
        if isinstance(allowed_special, set):
            return {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        raise ValueError(f"allowed_special={allowed_special!r} not understood")

    def encode(self, text: str, allowed_special: AllowedSpecialT = "none_raise") -> list[int]:
        """Encode text with longest-first special token matching and python -O safety."""
        special = self._resolve_special(text, allowed_special)
        if not special:
            return self.encode_ordinary(text)
        # Sort special tokens longest-first so shorter prefixes never shadow longer tokens.
        ordered_specials = sorted(special.keys(), key=len, reverse=True)
        special_pattern = "(" + "|".join(re.escape(k) for k in ordered_specials) + ")"
        chunks: list[str] = re.compile(special_pattern, cache_pattern=False).split(text)
        ids: list[int] = []
        for part in chunks:
            if not part:
                continue
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a Python string cleanly."""
        part_bytes = [self.token_raw_bytes(idx) for idx in ids]
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def encode_with_offsets(
        self, text: str, allowed_special: AllowedSpecialT = "none_raise"
    ) -> list[TokenOffsetItem]:
        """Encode text cleanly with exact byte and char offsets for interactive inspection."""
        ids = self.encode(text, allowed_special=allowed_special)
        return _map_ids_to_offsets(
            text=text,
            ids=ids,
            token_bytes_fn=self.token_raw_bytes,
            special_ids=self.inverse_special_tokens,
        )

    def save(self, file_prefix: str) -> None:
        """Save .model and .vocab files cleanly using UTF-8."""
        prefix_path = Path(file_prefix)
        model_file = prefix_path.with_suffix(".model")
        vocab_file = prefix_path.with_suffix(".vocab")
        if (
            "\n" in self.pattern
            or "\r" in self.pattern
            or any(any(ch.isspace() for ch in token) for token in self.special_tokens)
        ):
            raise ValueError("The minbpe v1 format requires single-line fields")
        with model_file.open("w", encoding="utf-8") as f:
            f.write("minbpe v1\n")
            f.write(f"{self.pattern}\n")
            f.write(f"{len(self.special_tokens)}\n")
            for special, idx in self.special_tokens.items():
                f.write(f"{special} {idx}\n")
            for idx1, idx2 in self.merges:
                f.write(f"{idx1} {idx2}\n")

        inverted_merges = {idx: pair for pair, idx in self.merges.items()}
        vocab = self.vocab
        with vocab_file.open("w", encoding="utf-8") as f:
            for idx, token in vocab.items():
                s = token.decode("utf-8", errors="replace")
                if idx in inverted_merges:
                    i0, i1 = inverted_merges[idx]
                    s0 = vocab[i0].decode("utf-8", errors="replace")
                    s1 = vocab[i1].decode("utf-8", errors="replace")
                    f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")
                else:
                    f.write(f"[{s}] {idx}\n")

    def clone_with_specials(self, extra_specials: dict[str, int]) -> FastRegexTokenizer:
        """Share the model with a fresh cache and, optionally, extended special tokens."""
        cloned = copy(self)
        cloned._chunk_cache = OrderedDict()
        cloned._clear_cache()
        cloned.register_special_tokens({**self.special_tokens, **extra_specials})
        return cloned

    def load(self, model_file: str) -> None:
        """Load a minbpe v1 file without changing the tokenizer on failure."""
        path = Path(model_file)
        if path.suffix != ".model":
            raise ValueError("model_file must end with .model")
        merges: dict[tuple[int, int], int] = {}
        special_tokens: dict[str, int] = {}
        with path.open("r", encoding="utf-8") as f:
            if f.readline().strip() != "minbpe v1":
                raise ValueError("Unsupported model version")
            pattern = f.readline().rstrip("\n")
            compiled = re.compile(pattern)
            num_special = int(f.readline().strip())
            if num_special < 0:
                raise ValueError("Invalid special token count")
            for _ in range(num_special):
                special, special_idx = f.readline().strip().split()
                if special in special_tokens:
                    raise ValueError("Duplicate special token")
                special_tokens[special] = int(special_idx)
            for idx, line in enumerate(f, start=256):
                idx1, idx2 = map(int, line.split())
                if (idx1, idx2) in merges:
                    raise ValueError("Duplicate merge")
                merges[(idx1, idx2)] = idx

        vocab = _merge_vocab(merges)
        _validate_special_tokens(special_tokens, vocab)
        self.pattern = pattern
        self.compiled_pattern = compiled
        self.merges = merges
        self._vocab = vocab
        self.register_special_tokens(special_tokens)
        self._clear_cache()


def _validate_special_tokens(tokens: dict[str, int], vocab: dict[int, bytes]) -> None:
    used: set[int] = set()
    for token, idx in tokens.items():
        if not isinstance(token, str) or not token:
            raise ValueError("Special tokens must be nonempty strings")
        token.encode("utf-8")
        if type(idx) is not int or idx < 0 or idx in used or idx in vocab:
            raise ValueError("Special token IDs must be distinct unused nonnegative integers")
        used.add(idx)


def _merge_vocab(
    merges: dict[tuple[int, int], int], *, max_token_bytes: int | None = None
) -> dict[int, bytes]:
    vocab = {idx: bytes([idx]) for idx in range(256)}
    for expected, ((left, right), idx) in enumerate(merges.items(), start=256):
        if idx != expected or left not in vocab or right not in vocab:
            raise ValueError("Invalid merge order or token reference")
        if max_token_bytes is not None and len(vocab[left]) + len(vocab[right]) > max_token_bytes:
            raise ValueError("Merged token exceeds its byte limit")
        vocab[idx] = vocab[left] + vocab[right]
    return vocab


_GPT4_SPECIAL_TOKENS: dict[str, int] = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|endofprompt|>": 100276,
}


def _recover_gpt4_merges(mergeable_ranks: dict[bytes, int]) -> dict[tuple[int, int], int]:
    merges: dict[tuple[int, int], int] = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue
        parts = [bytes([b]) for b in token]
        while True:
            min_idx: int | None = None
            min_rank: int | None = None
            for i in range(len(parts) - 1):
                pair_rank = mergeable_ranks.get(parts[i] + parts[i + 1])
                if pair_rank is not None and (min_rank is None or pair_rank < min_rank):
                    min_idx = i
                    min_rank = pair_rank
            if min_rank is None or min_rank >= rank or min_idx is None:
                break
            parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2 :]
        ix0 = mergeable_ranks[parts[0]]
        ix1 = mergeable_ranks[parts[1]]
        merges[(ix0, ix1)] = rank
    return merges


class FastGPT4Tokenizer(FastRegexTokenizer):
    """cl100k_base bit-exact GPT-4 tokenizer fixing special-token decode & save/load."""

    def __init__(self, *, chunk_cache_size: int = 16_384) -> None:
        super().__init__(pattern=GPT4_SPLIT_PATTERN, chunk_cache_size=chunk_cache_size)
        enc = tiktoken.get_encoding("cl100k_base")
        mergeable_ranks: dict[bytes, int] = dict(enc._mergeable_ranks)
        self.merges = _recover_gpt4_merges(mergeable_ranks)
        self._vocab = _merge_vocab(self.merges)
        self._raw_vocab = {rank: token for token, rank in mergeable_ranks.items()}
        self.byte_shuffle: dict[int, int] = {i: mergeable_ranks[bytes([i])] for i in range(256)}
        self.inverse_byte_shuffle: dict[int, int] = {v: k for k, v in self.byte_shuffle.items()}
        self.register_special_tokens(_GPT4_SPECIAL_TOKENS)

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Keep the pretrained cl100k_base vocabulary fixed."""
        raise NotImplementedError("FastGPT4Tokenizer is pretrained")

    def _encode_chunk(self, text_bytes: bytes) -> list[int]:
        permuted = bytes(self.byte_shuffle[b] for b in text_bytes)
        return super()._encode_chunk(permuted)

    def token_raw_bytes(self, idx: int) -> bytes:
        """Un-permute shuffled token bytes back into real UTF-8 bytes or special tokens."""
        if idx in self.inverse_special_tokens:
            return self.inverse_special_tokens[idx].encode("utf-8")
        if idx in self._raw_vocab:
            return self._raw_vocab[idx]
        raise ValueError(f"invalid token id: {idx}")

    def decode(self, ids: list[int]) -> str:
        """Decode GPT-4 token IDs including registered special tokens cleanly."""
        parts = [self.token_raw_bytes(idx) for idx in ids]
        return b"".join(parts).decode("utf-8", errors="replace")

    def save(self, file_prefix: str) -> None:
        """Persist FastGPT4Tokenizer merges, byte_shuffle, and special tokens to JSON model."""
        path = Path(file_prefix).with_suffix(".gpt4.json")
        payload: dict[str, Any] = {
            "format": "minbpe-gpt4-v1",
            "pattern": self.pattern,
            "byte_shuffle": [self.byte_shuffle[i] for i in range(256)],
            "special_tokens": self.special_tokens,
            "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as f:
                temporary = Path(f.name)
                json.dump(payload, f)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(self, model_file: str) -> None:
        """Validate and restore a complete .gpt4.json model."""
        limit = 8 * 1024 * 1024
        with Path(model_file).open("rb") as f:
            model = f.read(limit + 1)
        if len(model) > limit:
            raise ValueError("GPT-4 model exceeds the file size limit")
        raw = json.loads(model)
        if not isinstance(raw, dict) or raw.get("format") != "minbpe-gpt4-v1":
            raise ValueError("Unsupported FastGPT4Tokenizer model file")

        pattern, shuffle, entries, specials = (
            raw.get(key) for key in ("pattern", "byte_shuffle", "merges", "special_tokens")
        )
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("Invalid GPT-4 model pattern")
        compiled = re.compile(pattern)
        if (
            not isinstance(shuffle, list)
            or len(shuffle) != 256
            or any(type(value) is not int for value in shuffle)
            or set(shuffle) != set(range(256))
        ):
            raise ValueError("Invalid GPT-4 byte permutation")
        if not isinstance(entries, list) or len(entries) != 100_000:
            raise ValueError("Invalid GPT-4 merge table")
        merges: dict[tuple[int, int], int] = {}
        for entry in entries:
            if (
                not isinstance(entry, list)
                or len(entry) != 3
                or any(type(value) is not int for value in entry)
            ):
                raise ValueError("Invalid GPT-4 merge entry")
            left, right, idx = entry
            if (left, right) in merges:
                raise ValueError("Duplicate GPT-4 merge")
            merges[(left, right)] = idx
        vocab = _merge_vocab(merges, max_token_bytes=128)
        if not isinstance(specials, dict):
            raise ValueError("Invalid GPT-4 special token table")
        _validate_special_tokens(specials, vocab)
        inverse = {shuffled: raw_byte for raw_byte, shuffled in enumerate(shuffle)}
        raw_vocab = {idx: bytes(inverse[b] for b in token) for idx, token in vocab.items()}

        self.pattern = pattern
        self.compiled_pattern = compiled
        self.byte_shuffle = dict(enumerate(shuffle))
        self.inverse_byte_shuffle = inverse
        self.merges = merges
        self._vocab = vocab
        self._raw_vocab = raw_vocab
        self.register_special_tokens(specials)
        self._clear_cache()


def _map_ids_to_offsets(
    *,
    text: str,
    ids: list[int],
    token_bytes_fn: Callable[[int], bytes],
    special_ids: dict[int, str],
) -> list[TokenOffsetItem]:
    utf8_bytes = text.encode("utf-8")
    total_bytes = len(utf8_bytes)
    byte_to_char: list[int] = []
    for c_idx, ch in enumerate(text):
        byte_to_char.extend([c_idx] * len(ch.encode("utf-8")))

    items: list[TokenOffsetItem] = []
    pos = 0
    for i, tid in enumerate(ids):
        tok_bytes = token_bytes_fn(tid)
        if not tok_bytes or not utf8_bytes.startswith(tok_bytes, pos):
            raise ValueError("Token bytes do not match source text")
        b_start = pos
        b_end = pos + len(tok_bytes)
        pos = b_end
        c_start = byte_to_char[b_start]
        c_end = byte_to_char[b_end - 1] + 1

        try:
            decoded_tok = tok_bytes.decode("utf-8", errors="strict")
            split_flag = False
        except UnicodeDecodeError:
            decoded_tok = tok_bytes.decode("utf-8", errors="replace")
            split_flag = True

        items.append(
            TokenOffsetItem(
                index=i,
                token_id=tid,
                byte_start=b_start,
                byte_end=b_end,
                char_start=c_start,
                char_end=c_end,
                display_text=decoded_tok,
                utf8_hex=tok_bytes.hex(" "),
                is_special=tid in special_ids,
                is_multibyte_split=split_flag,
                color_bucket=i % 6,
            )
        )
    if pos != total_bytes:
        raise ValueError("Tokens do not cover source text")
    return items
