"""Baselines: the full article and head/tail truncation. No model, no question."""
from __future__ import annotations

from pcqa.compressors import register
from pcqa.compressors.base import Compressor

ELLIPSIS = "\n[...]\n"


@register
class FullContext(Compressor):
    """The uncompressed article. Run it at ratio 1.0 only."""

    name = "full"

    def _compress(self, document: str, question: str, target_tokens: int) -> str:
        return document


@register
class TruncateHead(Compressor):
    """Keep the beginning of the article."""

    name = "trunc_head"

    def _compress(self, document: str, question: str, target_tokens: int) -> str:
        return self.tokenizer.truncate(document, target_tokens, side="head")


@register
class TruncateTail(Compressor):
    """Keep the end of the article."""

    name = "trunc_tail"

    def _compress(self, document: str, question: str, target_tokens: int) -> str:
        return self.tokenizer.truncate(document, target_tokens, side="tail")


@register
class TruncateHeadTail(Compressor):
    """Keep the beginning and the end, with a marker where the middle was removed."""

    name = "trunc_headtail"

    def _compress(self, document: str, question: str, target_tokens: int) -> str:
        if self.tokenizer.count(document) <= target_tokens:
            return document
        budget = target_tokens - self.tokenizer.count(ELLIPSIS)
        if budget < 2:
            return self.tokenizer.truncate(document, target_tokens, side="head")
        head = budget - budget // 2
        tail = budget // 2
        return (
            self.tokenizer.truncate(document, head, side="head")
            + ELLIPSIS
            + self.tokenizer.truncate(document, tail, side="tail")
        )
