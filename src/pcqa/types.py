"""Data types shared by all modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

LETTERS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class Question:
    question_id: str
    article_id: str
    text: str
    options: tuple[str, ...]
    gold: str  # "A".."D"
    is_hard: bool


@dataclass(frozen=True)
class Article:
    article_id: str
    title: str
    text: str
    questions: tuple[Question, ...]


@dataclass(frozen=True)
class CompressionOutput:
    """What a compressor's `_compress` may return when it has more to report than text."""

    text: str
    aux_cost_usd: float = 0.0  # cost of API calls made by the compressor itself
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompressionResult:
    """What `Compressor.compress` returns. Token counts use the shared tokenizer."""

    text: str
    input_tokens: int
    output_tokens: int
    target_tokens: int
    compress_time_s: float
    aux_cost_usd: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def actual_ratio(self) -> float:
        return self.output_tokens / self.input_tokens if self.input_tokens else 0.0


@dataclass(frozen=True)
class AnswerOutput:
    predicted: str | None  # "A".."D", or None if the reply could not be parsed
    raw_response: str
    api_input_tokens: int | None
    api_output_tokens: int | None
    latency_s: float
    cost_usd: float | None  # None when prices are not set in the config
    unsure: bool = False  # prompt v2: the model marked its answer with "?"
