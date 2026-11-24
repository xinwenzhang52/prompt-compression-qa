"""QuALITY loading.

Each article appears on two lines of the raw files, each line with a different set
of questions. `load_quality` merges them, so one `Article` holds all its questions.
"""
from __future__ import annotations

import json
from pathlib import Path

from pcqa.types import LETTERS, Article, Question

FILE_TEMPLATE = "QuALITY.v1.0.1.htmlstripped.{split}"


def load_quality(split: str, data_dir: str | Path) -> list[Article]:
    """Load a split ("train" or "dev"), sorted by article id."""
    path = Path(data_dir) / FILE_TEMPLATE.format(split=split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for download instructions.")
    merged: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            entry = merged.setdefault(
                raw["article_id"],
                {"title": raw.get("title", ""), "text": raw["article"], "questions": {}},
            )
            if entry["text"] != raw["article"]:
                raise ValueError(f"article {raw['article_id']} has two different texts")
            for q in raw["questions"]:
                entry["questions"][q["question_unique_id"]] = Question(
                    question_id=q["question_unique_id"],
                    article_id=raw["article_id"],
                    text=q["question"].strip(),
                    options=tuple(o.strip() for o in q["options"]),
                    gold=LETTERS[q["gold_label"] - 1],
                    is_hard=bool(q["difficult"]),
                )
    return [
        Article(
            article_id=aid,
            title=e["title"],
            text=e["text"],
            questions=tuple(e["questions"][k] for k in sorted(e["questions"])),
        )
        for aid, e in sorted(merged.items())
    ]


def load_question_ids(path: str | Path) -> list[str]:
    """Read a question list file such as data/pilot_question_ids.json."""
    with open(path, encoding="utf-8") as f:
        return list(json.load(f)["question_ids"])


def select_questions(articles: list[Article], question_ids: list[str] | None) -> list[tuple[Article, Question]]:
    """Pair each selected question with its article. `None` selects every question."""
    pairs = [(a, q) for a in articles for q in a.questions]
    if question_ids is None:
        return pairs
    wanted = set(question_ids)
    found = [(a, q) for a, q in pairs if q.question_id in wanted]
    missing = wanted - {q.question_id for _, q in found}
    if missing:
        raise KeyError(f"{len(missing)} question ids not found in this split, e.g. {sorted(missing)[:3]}")
    return found
