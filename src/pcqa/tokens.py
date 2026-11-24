"""Shared token counting.

Every method's retention is measured with the same tokenizer, so that "50% retention"
means the same thing for all of them. The tokenizer name is stored in every record.

Billed tokens are a different number: they come from the answer model's API response
and are recorded separately in the answer records.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

DEFAULT_TOKENIZER = "cl100k_base"


class Tokenizer:
    """Counts tokens and cuts text to a token budget."""

    name: str

    def count(self, text: str) -> int:
        raise NotImplementedError

    def truncate(self, text: str, max_tokens: int, side: str = "head") -> str:
        """Keep the first (side="head") or last (side="tail") `max_tokens` tokens."""
        raise NotImplementedError


class TiktokenTokenizer(Tokenizer):
    """The project tokenizer. Needs internet on first use to fetch the vocabulary."""

    def __init__(self, name: str = DEFAULT_TOKENIZER, encoding=None):
        self.name = name
        if encoding is None:
            import tiktoken

            encoding = tiktoken.get_encoding(name)
        self._enc = encoding

    def _encode(self, text: str) -> list[int]:
        # disallowed_special=() treats strings such as "<|endoftext|>" as plain text.
        return self._enc.encode(text, disallowed_special=())

    def count(self, text: str) -> int:
        return len(self._encode(text))

    def truncate(self, text: str, max_tokens: int, side: str = "head") -> str:
        _check_side(side)
        ids = self._encode(text)
        if max_tokens <= 0:
            return ""
        if len(ids) <= max_tokens:
            return text
        kept = ids[:max_tokens] if side == "head" else ids[-max_tokens:]
        return self._enc.decode(kept)


class RegexTokenizer(Tokenizer):
    """Dependency-free tokenizer (words and punctuation marks).

    For unit tests and offline development only. Do not use it for reported results.
    """

    name = "regex"
    _pattern = re.compile(r"\w+|[^\w\s]")

    def count(self, text: str) -> int:
        return sum(1 for _ in self._pattern.finditer(text))

    def truncate(self, text: str, max_tokens: int, side: str = "head") -> str:
        _check_side(side)
        if max_tokens <= 0:
            return ""
        spans = [m.span() for m in self._pattern.finditer(text)]
        if len(spans) <= max_tokens:
            return text
        if side == "head":
            return text[: spans[max_tokens - 1][1]]
        return text[spans[-max_tokens][0] :]


def _check_side(side: str) -> None:
    if side not in ("head", "tail"):
        raise ValueError(f"side must be 'head' or 'tail', got {side!r}")


@lru_cache(maxsize=None)
def _build(name: str) -> Tokenizer:
    if name == "regex":
        return RegexTokenizer()
    return TiktokenTokenizer(name)


def get_tokenizer(name: str | None = None) -> Tokenizer:
    """Return the shared tokenizer.

    Order of precedence: explicit `name`, then the PCQA_TOKENIZER environment
    variable, then DEFAULT_TOKENIZER.
    """
    return _build(name or os.environ.get("PCQA_TOKENIZER") or DEFAULT_TOKENIZER)
