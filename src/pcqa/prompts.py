"""The answer prompt. It is the same for every method and every model.

Change PROMPT_VERSION whenever the wording changes; it is stored in every answer record.
"""
from __future__ import annotations

import re

from pcqa.types import LETTERS, Question

PROMPT_VERSION = "v1"

SYSTEM = "You answer multiple-choice questions about a passage. Reply with a single letter: A, B, C, or D."

USER_TEMPLATE = """Passage:
{context}

Question: {question}
{options}

Answer with a single letter (A, B, C, or D)."""


def format_options(question: Question) -> str:
    return "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, question.options))


def build_prompt(context: str, question: Question) -> str:
    return USER_TEMPLATE.format(context=context, question=question.text, options=format_options(question))


def build_query(question: Question, include_options: bool) -> str:
    """The string given to question-aware compressors. One setting for all methods."""
    if include_options:
        return f"{question.text}\n{format_options(question)}"
    return question.text


_BARE = re.compile(r"^\(?([A-D])\)?[.:)]?$")
_PHRASE = re.compile(r"answer\s*(?:is|:)?\s*\(?([A-D])\b", re.IGNORECASE)
_LEADING = re.compile(r"^\(?([A-D])[.:)]")


def parse_answer(reply: str) -> str | None:
    """Extract the chosen letter, or None if the reply does not clearly state one."""
    text = reply.strip()
    for pattern in (_BARE, _PHRASE, _LEADING):
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    return None
