"""Shared fixtures. Tests use the offline regex tokenizer and synthetic data, so they
need no dataset, no internet, and no API key."""
from __future__ import annotations

import json

import pytest

from pcqa.data import load_quality
from pcqa.tokens import RegexTokenizer


@pytest.fixture(autouse=True)
def offline_tokenizer(monkeypatch):
    monkeypatch.setenv("PCQA_TOKENIZER", "regex")


@pytest.fixture
def tokenizer():
    return RegexTokenizer()


def _raw_line(article_id: str, set_id: str, n_questions: int, text: str) -> dict:
    return {
        "article_id": article_id,
        "set_unique_id": set_id,
        "title": f"Story {article_id}",
        "article": text,
        "questions": [
            {
                "question": f"What happens in part {i} of story {article_id}? ",
                "question_unique_id": f"{article_id}_{set_id}_{i}",
                "options": [f"option {letter} for {i}" for letter in "abcd"],
                "gold_label": (i % 4) + 1,
                "difficult": i % 2,
            }
            for i in range(1, n_questions + 1)
        ],
    }


@pytest.fixture
def quality_dir(tmp_path):
    """A tiny dataset in the raw QuALITY format: 3 articles, each on two lines."""
    lines = []
    for article_id in ("100", "200", "300"):
        text = " ".join(f"Sentence {k} of story {article_id} tells a small fact." for k in range(1, 81))
        lines.append(_raw_line(article_id, "SETA", 3, text))
        lines.append(_raw_line(article_id, "SETB", 2, text))
    path = tmp_path / "QuALITY.v1.0.1.htmlstripped.train"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def articles(quality_dir):
    return load_quality("train", quality_dir)
