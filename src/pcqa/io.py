"""JSONL files: the only thing the compression side and the answer side share.

Two record types, one per line:

* compressed record: one question x method x target ratio (written by run_compress.py)
* answer record: one question x method x target ratio x model (written by run_answer.py)

See docs/INTERFACE.md for the field descriptions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from pcqa import SCHEMA_VERSION

_OPT_INT = (int, type(None))
_OPT_NUM = (int, float, type(None))
_NUM = (int, float)

COMPRESSED_FIELDS: dict[str, Any] = {
    "schema_version": int,
    "question_id": str,
    "article_id": str,
    "method": str,
    "target_ratio": _NUM,
    "query": str,
    "compressed_text": str,
    "input_tokens": int,
    "output_tokens": int,
    "target_tokens": int,
    "actual_ratio": _NUM,
    "compress_time_s": _NUM,
    "aux_cost_usd": _NUM,
    "tokenizer": str,
    "meta": dict,
}

ANSWER_FIELDS: dict[str, Any] = {
    "schema_version": int,
    "question_id": str,
    "article_id": str,
    "method": str,
    "target_ratio": _NUM,
    "model": str,
    "prompt_version": str,
    "predicted": (str, type(None)),
    "gold": str,
    "correct": bool,
    "is_hard": bool,
    "input_tokens": int,
    "output_tokens": int,
    "compress_time_s": _NUM,
    "aux_cost_usd": _NUM,
    "api_input_tokens": _OPT_INT,
    "api_output_tokens": _OPT_INT,
    "answer_latency_s": _NUM,
    "answer_cost_usd": _OPT_NUM,
    "raw_response": str,
}


# Present in records written since prompt v2; older answer files do not have it.
OPTIONAL_ANSWER_FIELDS: dict[str, Any] = {"unsure": bool}


def _validate(record: dict, fields: dict[str, Any], kind: str) -> dict:
    missing = [k for k in fields if k not in record]
    if missing:
        raise ValueError(f"{kind} record is missing fields: {missing}")
    for key, expected in fields.items():
        value = record[key]
        # bool is a subclass of int in Python; do not accept it where a number is expected.
        if isinstance(value, bool) and expected is not bool:
            raise ValueError(f"{kind} record field {key!r} must not be a bool")
        if not isinstance(value, expected):
            raise ValueError(f"{kind} record field {key!r} has type {type(value).__name__}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{kind} record has schema_version {record['schema_version']}, expected {SCHEMA_VERSION}")
    return record


def validate_compressed(record: dict) -> dict:
    return _validate(record, COMPRESSED_FIELDS, "compressed")


def validate_answer(record: dict) -> dict:
    for key, expected in OPTIONAL_ANSWER_FIELDS.items():
        if key in record and not isinstance(record[key], expected):
            raise ValueError(f"answer record field {key!r} has type {type(record[key]).__name__}")
    return _validate(record, ANSWER_FIELDS, "answer")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, records: Iterable[dict], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def run_name(method: str, target_ratio: float) -> str:
    """File stem for one method at one ratio, e.g. "bm25_r0.50"."""
    return f"{method}_r{target_ratio:.2f}"


def compressed_path(results_dir: str | Path, question_set: str, method: str, target_ratio: float) -> Path:
    return Path(results_dir) / "compressed" / question_set / f"{run_name(method, target_ratio)}.jsonl"


def answers_path(
    results_dir: str | Path, question_set: str, model_key: str, prompt_version: str, method: str, target_ratio: float
) -> Path:
    """Answers live in a folder named after the model and the prompt version, e.g. haiku_v2."""
    folder = f"{model_key}_{prompt_version}"
    return Path(results_dir) / "answers" / question_set / folder / f"{run_name(method, target_ratio)}.jsonl"
