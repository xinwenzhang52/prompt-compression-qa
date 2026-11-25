import pytest

from pcqa.compressors import get_compressor
from pcqa.io import (
    answers_path, compressed_path, read_jsonl, run_name, validate_answer, validate_compressed, write_jsonl,
)
from pcqa.pipeline import compress_question


@pytest.fixture
def record(articles):
    article = articles[0]
    return compress_question(get_compressor("trunc_head"), article, article.questions[0], 0.5)


def test_valid_record_passes(record):
    assert validate_compressed(record) is record
    assert record["tokenizer"] == "regex"


def test_missing_field_is_rejected(record):
    del record["compress_time_s"]
    with pytest.raises(ValueError, match="compress_time_s"):
        validate_compressed(record)


def test_wrong_type_is_rejected(record):
    record["output_tokens"] = "12"
    with pytest.raises(ValueError, match="output_tokens"):
        validate_compressed(record)


def test_bool_is_not_a_number(record):
    record["input_tokens"] = True
    with pytest.raises(ValueError, match="input_tokens"):
        validate_compressed(record)


def test_wrong_schema_version_is_rejected(record):
    record["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        validate_compressed(record)


def test_answer_validation_needs_all_fields():
    with pytest.raises(ValueError, match="missing"):
        validate_answer({"schema_version": 1})


def test_jsonl_round_trip_and_append(tmp_path, record):
    path = tmp_path / "nested" / "out.jsonl"
    assert write_jsonl(path, [record]) == 1
    assert write_jsonl(path, [record], append=True) == 1
    assert list(read_jsonl(path)) == [record, record]


def test_file_names():
    assert run_name("bm25", 0.5) == "bm25_r0.50"
    assert compressed_path("results", "pilot", "bm25", 0.25).as_posix() == "results/compressed/pilot/bm25_r0.25.jsonl"
    assert (
        answers_path("results", "eval", "haiku", "v2", "full", 1.0).as_posix()
        == "results/answers/eval/haiku_v2/full_r1.00.jsonl"
    )


def test_unsure_is_optional_but_typed():
    from pcqa.answer import MockAnswerer
    from pcqa.io import ANSWER_FIELDS

    base = {k: None for k in ANSWER_FIELDS}
    with pytest.raises(ValueError, match="unsure"):
        validate_answer({**base, "unsure": "yes"})
    assert MockAnswerer().prompt_version == "v2"
