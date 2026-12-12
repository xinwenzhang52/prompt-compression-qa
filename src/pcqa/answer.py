"""Answer models: the Anthropic API and an offline mock for development."""
from __future__ import annotations

import hashlib
import time
from typing import Protocol

from pcqa.prompts import PROMPT_VERSION, build_prompt, parse_answer, parse_unsure, system_prompt
from pcqa.types import LETTERS, AnswerOutput, Question


class Answerer(Protocol):
    model_id: str
    prompt_version: str

    def answer(self, context: str, question: Question) -> AnswerOutput: ...


class MockAnswerer:
    """Picks a fixed pseudo-random letter per question. No API call, no key.

    For pipeline and demo development only. Its records carry model "mock" so they
    cannot be mistaken for real results.
    """

    model_id = "mock"

    def __init__(self, prompt_version: str = PROMPT_VERSION):
        self.prompt_version = prompt_version

    def answer(self, context: str, question: Question) -> AnswerOutput:
        digest = hashlib.sha256(question.question_id.encode("utf-8")).digest()
        letter = LETTERS[digest[0] % len(LETTERS)]
        return AnswerOutput(
            predicted=letter,
            raw_response=letter,
            api_input_tokens=None,
            api_output_tokens=None,
            latency_s=0.0,
            cost_usd=None,
        )


class AnthropicAnswerer:
    """Calls the Anthropic Messages API once per question.

    `latency_s` is the wall-clock time of the call, including any retries made by the SDK.
    `cost_usd` is None unless both prices are given.

    Claude Haiku 5.5 thinks by default, and thinking tokens count toward `max_tokens`,
    so a small `max_tokens` can end the reply before any text. Either turn thinking off
    (`thinking="disabled"`, the default in our config: the answer is one letter) or
    leave it on and raise `max_tokens`. `effort` is sent as `output_config.effort`.
    The model rejects sampling parameters, so leave `temperature` unset for it.
    """

    def __init__(
        self,
        model_id: str,
        max_tokens: int = 16,
        temperature: float | None = None,
        thinking: str | None = None,
        effort: str | None = None,
        input_usd_per_mtok: float | None = None,
        output_usd_per_mtok: float | None = None,
        prompt_version: str = PROMPT_VERSION,
        max_retries: int = 5,
        client=None,
    ):
        system_prompt(prompt_version)  # fail early on an unknown version
        if thinking not in (None, "disabled", "adaptive", "between_tools"):
            raise ValueError(f"thinking must be 'disabled', 'adaptive', 'between_tools', or None, got {thinking!r}")
        if client is None:
            import anthropic

            # Reads ANTHROPIC_API_KEY. Retries rate-limit and server errors with backoff.
            client = anthropic.Anthropic(max_retries=max_retries)
        self.client = client
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.thinking = thinking
        self.effort = effort
        self.prompt_version = prompt_version
        self.input_usd_per_mtok = input_usd_per_mtok
        self.output_usd_per_mtok = output_usd_per_mtok

    def _cost(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.input_usd_per_mtok is None or self.output_usd_per_mtok is None:
            return None
        return (input_tokens * self.input_usd_per_mtok + output_tokens * self.output_usd_per_mtok) / 1e6

    def answer(self, context: str, question: Question) -> AnswerOutput:
        request = dict(
            model=self.model_id,
            max_tokens=self.max_tokens,
            system=system_prompt(self.prompt_version),
            messages=[{"role": "user", "content": build_prompt(context, question, self.prompt_version)}],
        )
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.thinking is not None:
            request["thinking"] = {"type": self.thinking}
        if self.effort is not None:
            request["output_config"] = {"effort": self.effort}

        start = time.perf_counter()
        response = self.client.messages.create(**request)
        latency = time.perf_counter() - start

        reply = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        return AnswerOutput(
            predicted=parse_answer(reply),
            raw_response=reply,
            api_input_tokens=input_tokens,
            api_output_tokens=output_tokens,
            latency_s=latency,
            cost_usd=self._cost(input_tokens, output_tokens),
            unsure=parse_unsure(reply),
        )


def make_answerer(
    model_key: str, config: dict, prompt_version: str | None = None, max_retries: int | None = None
) -> Answerer:
    """Build the answerer for a model key from the config (for example "haiku") or "mock".

    `prompt_version` overrides answer.prompt_version from the config. `max_retries=0`
    turns off the SDK's automatic retries, which is what a latency measurement needs.
    """
    answer_cfg = config["answer"]
    prompt_version = prompt_version or answer_cfg.get("prompt_version", PROMPT_VERSION)
    if model_key == "mock":
        return MockAnswerer(prompt_version)
    if model_key not in answer_cfg["models"]:
        raise KeyError(f"unknown model {model_key!r}; choose from {sorted(answer_cfg['models'])} or 'mock'")
    model = answer_cfg["models"][model_key]
    return AnthropicAnswerer(
        model_id=model["id"],
        max_tokens=answer_cfg["max_tokens"],
        temperature=answer_cfg.get("temperature"),
        # A model can set its own value: the API names "no thinking" differently per model.
        thinking=model.get("thinking", answer_cfg.get("thinking")),
        effort=model.get("effort", answer_cfg.get("effort")),
        prompt_version=prompt_version,
        input_usd_per_mtok=model.get("input_usd_per_mtok"),
        output_usd_per_mtok=model.get("output_usd_per_mtok"),
        **({} if max_retries is None else {"max_retries": max_retries}),
    )
