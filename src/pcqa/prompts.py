"""The answer prompts. One version is used for every method and every model in a run.

The version is stored in every answer record and in the answers folder name, so
results from different prompt versions are never mixed.

v1: asks for a single letter. The model sometimes refuses when the passage lacks the
    evidence; a refusal counts as wrong.
v2: forced choice. The model must always give a letter, and adds a question mark when
    the passage does not contain enough information ("B?"). This gives two numbers from
    one call: accuracy, and how often the model found the evidence missing.
v3: like v2 but stricter, and it says so when there is no passage. Made for the
    no-passage baseline, where v2 still got a refusal on almost half of the questions.
    Use it for that baseline only; the main results use v2.
"""
from __future__ import annotations

import re

from pcqa.types import LETTERS, Question

PROMPT_VERSION = "v2"  # the default; override with answer.prompt_version in the config

PROMPTS = {
    "v1": {
        "system": "You answer multiple-choice questions about a passage. Reply with a single letter: A, B, C, or D.",
        "instruction": "Answer with a single letter (A, B, C, or D).",
    },
    "v2": {
        "system": (
            "You answer multiple-choice questions about a passage. Always reply with exactly one letter: "
            "A, B, C, or D. Never refuse and never explain. If the passage does not contain enough "
            "information to be sure, give your best guess and put a question mark after the letter, "
            "for example: B?"
        ),
        "instruction": (
            "Answer with a single letter (A, B, C, or D). If the passage does not give enough "
            "information, give your best guess followed by a question mark."
        ),
    },
    "v3": {
        "system": (
            "You answer multiple-choice questions. You must always reply with exactly one letter: "
            "A, B, C, or D. A reply without a letter is invalid. If there is no passage, or the passage "
            "does not help, choose the option that seems most plausible and put a question mark after "
            "the letter, for example: B?"
        ),
        "instruction": (
            "Reply with one letter (A, B, C, or D). If you cannot tell, give your best guess followed "
            "by a question mark. Do not write anything else."
        ),
    },
}

NO_PASSAGE_NOTE = "(No passage is provided for this question.)"

USER_TEMPLATE = """Passage:
{context}

Question: {question}
{options}

{instruction}"""


def _prompt(version: str) -> dict:
    if version not in PROMPTS:
        raise KeyError(f"unknown prompt version {version!r}; choose from {sorted(PROMPTS)}")
    return PROMPTS[version]


def system_prompt(version: str = PROMPT_VERSION) -> str:
    return _prompt(version)["system"]


def format_options(question: Question) -> str:
    return "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, question.options))


def build_prompt(context: str, question: Question, version: str = PROMPT_VERSION) -> str:
    if version == "v3" and not context.strip():
        context = NO_PASSAGE_NOTE
    return USER_TEMPLATE.format(
        context=context,
        question=question.text,
        options=format_options(question),
        instruction=_prompt(version)["instruction"],
    )


def build_query(question: Question, include_options: bool) -> str:
    """The string given to question-aware compressors. One setting for all methods."""
    if include_options:
        return f"{question.text}\n{format_options(question)}"
    return question.text


_BARE = re.compile(r"^\(?([A-D])\)?\s?\??[.:)]?$")
_PHRASE = re.compile(r"answer\s*(?:is|:)?\s*\(?([A-D])\b", re.IGNORECASE)
_LEADING = re.compile(r"^\(?([A-D])(?:[.:)]|\)?\s?\?(?:\s|$))")


def parse_answer(reply: str) -> str | None:
    """Extract the chosen letter, or None if the reply does not clearly state one."""
    text = reply.strip()
    for pattern in (_BARE, _PHRASE, _LEADING):
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    return None


def parse_unsure(reply: str) -> bool:
    """True if the reply gives a letter followed by a question mark ("B?", "(B)?")."""
    letter = parse_answer(reply)
    if letter is None:
        return False
    return re.search(rf"(?<![A-Za-z]){letter}\)?\s?\?", reply, re.IGNORECASE) is not None
