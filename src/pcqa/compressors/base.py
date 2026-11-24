"""The compressor interface. Every method implements `_compress` and nothing else.

The base class does the measuring (token counts, wall-clock time) so that all methods
are measured the same way.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import ClassVar

from pcqa.tokens import Tokenizer, get_tokenizer
from pcqa.types import CompressionOutput, CompressionResult


class Compressor(ABC):
    #: Registry name. Also used in result file names. Lowercase, no spaces.
    name: ClassVar[str]
    #: True if the output depends on the question. If False, the runner compresses
    #: each article once per ratio and reuses the result for all its questions.
    question_aware: ClassVar[bool] = False

    def __init__(self, tokenizer: Tokenizer | None = None):
        self.tokenizer = tokenizer or get_tokenizer()
        self.setup_time_s: float | None = None

    def setup(self) -> None:
        """Load models and other one-time resources. Timed separately from compression."""

    @abstractmethod
    def _compress(self, document: str, question: str, target_tokens: int) -> str | CompressionOutput:
        """Return the compressed document.

        Args:
            document: the full article text.
            question: the query string. Question-agnostic methods must ignore it.
            target_tokens: the token budget, counted with `self.tokenizer`.
                Aim for it; the actual count is measured and recorded by the caller.
        """

    def ensure_setup(self) -> None:
        if self.setup_time_s is None:
            start = time.perf_counter()
            self.setup()
            self.setup_time_s = time.perf_counter() - start

    def compress(self, document: str, question: str, target_ratio: float) -> CompressionResult:
        """Compress `document` to about `target_ratio` of its tokens.

        `compress_time_s` covers `_compress` only: no model loading and no caching.
        """
        if not 0.0 < target_ratio <= 1.0:
            raise ValueError(f"target_ratio must be in (0, 1], got {target_ratio}")
        self.ensure_setup()
        input_tokens = self.tokenizer.count(document)
        target_tokens = max(1, round(input_tokens * target_ratio))

        start = time.perf_counter()
        out = self._compress(document, question, target_tokens)
        elapsed = time.perf_counter() - start

        if isinstance(out, str):
            out = CompressionOutput(text=out)
        return CompressionResult(
            text=out.text,
            input_tokens=input_tokens,
            output_tokens=self.tokenizer.count(out.text),
            target_tokens=target_tokens,
            compress_time_s=elapsed,
            aux_cost_usd=out.aux_cost_usd,
            meta=dict(out.meta),
        )
