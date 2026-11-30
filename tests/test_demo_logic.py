"""The logic behind the demo page (src/pcqa/demo.py) and the check script (demo/preflight.py)."""
import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml

from pcqa import demo
from pcqa.compressors import get_compressor
from pcqa.types import AnswerOutput

PREFLIGHT = Path(__file__).resolve().parents[1] / "demo" / "preflight.py"


@pytest.fixture
def sample(articles):
    article = articles[0]
    return demo.Sample(article, article.questions[0], "example", "")


def spans_of(method, sample, ratio=0.25, **kwargs):
    compressed = demo.compress_live(get_compressor(method, **kwargs), sample, ratio, False)
    return demo.kept_spans(sample.article.text, compressed["compressed_text"])


def test_kept_spans_of_truncation(sample):
    (start, end), = spans_of("trunc_head", sample)[0]
    assert start == 0 and 0.2 < end < 0.3
    (start, end), = spans_of("trunc_tail", sample)[0]
    assert 0.7 < start < 0.8 and end == pytest.approx(1.0)
    spans, share = spans_of("trunc_headtail", sample)
    assert len(spans) == 2 and spans[0][0] == 0 and spans[1][1] == pytest.approx(1.0)
    assert share == 1.0  # the marker for the removed middle is not counted as missing text


def test_kept_spans_of_the_fixed_baselines(sample):
    assert spans_of("full", sample, 1.0) == ([(0.0, 1.0)], 1.0)
    assert spans_of("no_passage", sample, 0.0) == ([], 0.0)


def test_kept_spans_of_chunk_selection_are_in_order_and_within_budget(sample):
    spans, share = spans_of("bm25", sample)
    assert share == 1.0 and spans == sorted(spans)
    assert all(0 <= start < end <= 1 for start, end in spans)
    assert 0.1 < sum(end - start for start, end in spans) < 0.3


def test_kept_spans_reports_text_that_is_not_from_the_article(sample):
    words = sample.article.text.split()
    thinned = " ".join(words[::2])  # every second word: no stretch of it is in the article
    spans, share = demo.kept_spans(sample.article.text, thinned)
    assert spans == [] and share == 0.0
    assert demo.kept_spans("", "anything") == ([], 0.0)


def test_kept_spans_merges_neighbors_and_handles_reordered_pieces():
    article = "First paragraph here.\n\nSecond paragraph here.\n\nThird one.\n\nThe last paragraph of all."
    spans, share = demo.kept_spans(article, "First paragraph here.\n\nSecond paragraph here.")
    assert len(spans) == 1 and spans[0][0] == 0 and share == 1.0
    spans, share = demo.kept_spans(article, "The last paragraph of all.\n\nFirst paragraph here.")  # a method that reorders
    assert len(spans) == 2 and spans[0][0] == 0 and spans[1][1] == 1.0 and share == 1.0
    # Stretches joined by single line breaks are still found; a very short line is not trusted.
    spans, share = demo.kept_spans(article, "Second paragraph here.\nThe last paragraph of all.\nhere.")
    assert len(spans) == 2 and spans[1][1] == 1.0 and 0.8 < share < 1.0


def test_labels_and_ratios():
    assert demo.label("bm25") == "BM25 chunk selection" and demo.label("new_method") == "new_method"
    assert demo.short_label("trunc_tail") == "Keep the end" and demo.short_label("llmlingua2") == "LLMLingua-2"
    assert len({demo.short_label(m) for m in demo.METHOD_LABELS}) == len(demo.METHOD_LABELS)  # no two alike
    assert max(len(demo.short_label(m)) for m in demo.METHOD_LABELS) <= 23  # fits the method picker
    assert demo.effective_ratio("full", 0.25) == 1.0 and demo.effective_ratio("bm25", 0.25) == 0.25
    assert demo.base_method("llm_summary-single-call-target-25") == "llm_summary"
    assert set(demo.DEFAULT_METHODS) <= set(demo.FAST_METHODS)


def test_verdict_and_cost():
    answer = {"predicted": "B", "correct": True, "unsure": True, "answer_cost_usd": 0.0002, "aux_cost_usd": 0.001}
    assert demo.verdict(answer) == "B? · correct" and demo.total_cost(answer) == pytest.approx(0.0012)
    assert demo.verdict({"predicted": None, "correct": False, "unsure": False}) == "no letter · wrong"
    assert demo.total_cost({"answer_cost_usd": None, "aux_cost_usd": 0.0}) is None


def test_explain_error_gives_a_next_step():
    def error(name, base=Exception, text="boom"):
        return type(name, (base,), {})(text)

    assert "API key was rejected" in demo.explain_error(error("AuthenticationError"))
    assert "network" in demo.explain_error(error("APIConnectionError"))
    assert "network" in demo.explain_error(error("APITimeoutError"))
    assert "Wait a few seconds" in demo.explain_error(error("RateLimitError"))
    assert "pip install -r requirements.txt" in demo.explain_error(ModuleNotFoundError("No module named 'torch'"))
    assert "could not load its model" in demo.explain_error(OSError("no space left on device"))
    assert demo.explain_error(ValueError("bad ratio")) == "ValueError: bad ratio"


def test_backup_round_trip_and_damaged_file(sample, tmp_path):
    compressed = demo.compress_live(get_compressor("trunc_head"), sample, 0.5, False)

    class Stub:
        model_id, prompt_version = "stub", "v2"

        def answer(self, context, question):
            return AnswerOutput("A", "A", 10, 1, 0.1, 0.0001)

    answer = demo.answer_live(Stub(), sample, compressed)
    path = demo.backup_path(tmp_path, sample.question.question_id, "trunc_head", 0.5, "haiku")
    assert path.name.endswith("__trunc_head__r0.50__haiku.json") and demo.load_backup(path) is None
    demo.save_backup(path, compressed, answer)
    loaded = demo.load_backup(path)
    assert loaded["answer"] == answer and loaded["compressed"] == compressed and loaded["saved_at"].startswith("20")
    assert demo.backup_path(tmp_path, "q", "full", 0.25, "haiku").name == "q__full__r1.00__haiku.json"
    path.write_text('{"saved_at": "x", "compressed": {}, "answer": {}}')
    assert demo.load_backup(path) is None
    path.write_text("not json")
    assert demo.load_backup(path) is None


def test_answer_all_keeps_the_other_answers_when_one_call_fails(sample):
    compressed = {m: demo.compress_live(get_compressor(m), sample, 0.25, False) for m in ("trunc_head", "trunc_tail", "bm25")}

    class Flaky:
        model_id, prompt_version = "stub", "v2"

        def answer(self, context, question):
            if context == compressed["trunc_tail"]["compressed_text"]:
                raise TimeoutError("too slow")
            return AnswerOutput("A", "A", 10, 1, 0.1, 0.0001)

    answers = demo.answer_all(Flaky(), sample, compressed)
    assert list(answers) == ["trunc_head", "trunc_tail", "bm25"]
    assert isinstance(answers["trunc_tail"], TimeoutError)
    assert answers["trunc_head"]["method"] == "trunc_head" and answers["bm25"]["predicted"] == "A"
    assert demo.answer_all(Flaky(), sample, {}) == {}


def test_no_passage_is_answered_with_the_floor_prompt(sample):
    compressed = {m: demo.compress_live(get_compressor(m), sample, 0.25, False) for m in ("full", "no_passage")}

    class Named:
        model_id = "stub"

        def __init__(self, prompt_version):
            self.prompt_version = prompt_version

        def answer(self, context, question):
            return AnswerOutput("A", "A", 10, 1, 0.1, 0.0001)

    answers = demo.answer_all(Named("v2"), sample, compressed, floor_answerer=Named(demo.FLOOR_PROMPT))
    assert answers["full"]["prompt_version"] == "v2" and answers["no_passage"]["prompt_version"] == "v3"
    answers = demo.answer_all(Named("v2"), sample, compressed)  # no floor answerer given: one prompt for all
    assert answers["no_passage"]["prompt_version"] == "v2"


def test_limit_waiting_sets_a_timeout_on_api_clients():
    class Client:
        def with_options(self, **options):
            self.options = options
            return self

    class Answerer:
        client = Client()

    answerer = demo.limit_waiting(Answerer(), timeout_s=12.0)
    assert answerer.client.options == {"timeout": 12.0}
    assert demo.limit_waiting(object()) is not None  # the mock model has no client: nothing to do


def record(question_id, method, ratio, correct, article="1"):
    return {"question_id": question_id, "article_id": article, "method": method, "target_ratio": ratio,
            "correct": correct, "predicted": "A" if correct else None, "input_tokens": 1000,
            "output_tokens": round(1000 * ratio), "compress_time_s": 0.5, "aux_cost_usd": 0.001,
            "answer_cost_usd": 0.0002}


def write(folder, name, records):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("\n".join(json.dumps(r) for r in records) + "\n")


def test_load_eval_run_and_summary(tmp_path):
    folder = demo.eval_folder(tmp_path, "eval", "haiku", "v2")
    assert folder == tmp_path / "answers" / "eval" / "haiku_v2" and demo.load_eval_run(folder) == {}
    write(folder, "bm25_r0.25.jsonl", [record("q1", "bm25", 0.25, True), record("q2", "bm25", 0.25, False, "2")])
    write(folder, "bm25_r0.50.jsonl", [record("q1", "bm25", 0.5, True)])
    write(folder, "full_r1.00.jsonl", [record("q1", "full", 1.0, True), record("q2", "full", 1.0, True, "2")])
    # A tagged file is filed under the plain method name; the first of two wins.
    write(folder, "llm_summary-a_r0.25.jsonl", [record("q1", "llm_summary-a", 0.25, False)])
    write(folder, "llm_summary-b_r0.25.jsonl", [record("q1", "llm_summary-b", 0.25, True)])
    write(folder, "notes.jsonl", [{"question_id": "x"}])  # not a result file
    (folder / "bm25_r0.25.meta.json").write_text("{}")
    runs = demo.load_eval_run(folder)
    assert set(runs) == {("bm25", 0.25), ("bm25", 0.5), ("full", 1.0), ("llm_summary", 0.25)}
    assert runs[("llm_summary", 0.25)]["q1"]["method"] == "llm_summary-a"

    rows = demo.eval_summary(runs, 0.25)
    assert [r["method"] for r in rows] == ["full", "bm25", "llm_summary"]  # best first; full is always included
    bm25 = rows[1]
    assert bm25["accuracy"] == 0.5 and bm25["n_questions"] == 2 and bm25["no_letter_rate"] == 0.5
    assert bm25["mean_passage_tokens"] == 250 and bm25["mean_cost_usd"] == pytest.approx(0.0012)
    assert bm25["ci_low"] <= 0.5 <= bm25["ci_high"]
    assert [r["method"] for r in demo.eval_summary(runs, 0.5)] == ["full", "bm25"]


def demo_config(tmp_path, quality_dir, samples: dict) -> Path:
    (tmp_path / "samples.json").write_text(json.dumps(samples))
    config = {
        "data_dir": str(quality_dir), "results_dir": str(tmp_path / "results"), "tokenizer": "regex",
        "retention_ratios": [0.25, 0.5], "query_includes_options": False,
        "question_sets": {"pilot": {"split": "train", "question_ids": None}},
        "answer": {"max_tokens": 16, "models": {"haiku": {"id": "x"}}},
        "demo": {"sample_inputs": str(tmp_path / "samples.json")},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_load_samples_keeps_file_order_and_labels(tmp_path, quality_dir):
    path = demo_config(tmp_path, quality_dir, {"question_set": "pilot", "samples": [
        {"question_id": "300_SETA_2", "label": "Late answer", "look_for": "Watch the bars."},
        {"question_id": "100_SETB_1"},
    ]})
    question_set, samples = demo.load_samples(yaml.safe_load(path.read_text()))
    assert question_set == "pilot"
    assert [s.question.question_id for s in samples] == ["300_SETA_2", "100_SETB_1"]
    assert samples[0].label == "Late answer" and samples[0].look_for == "Watch the bars."
    assert samples[1].label == "Story 100" and samples[1].look_for == ""
    assert samples[0].article.article_id == "300"

    path = demo_config(tmp_path, quality_dir, {"question_set": "pilot", "question_ids": ["200_SETA_1"]})
    assert [s.question.question_id for s in demo.load_samples(yaml.safe_load(path.read_text()))[1]] == ["200_SETA_1"]
    path = demo_config(tmp_path, quality_dir, {"question_set": "pilot", "question_ids": ["999_NOPE_1"]})
    with pytest.raises(KeyError):
        demo.load_samples(yaml.safe_load(path.read_text()))


def preflight(*args, monkeypatch, config):
    monkeypatch.setattr(sys, "argv", ["preflight.py", *args, "--config", str(config)])
    try:
        runpy.run_path(str(PREFLIGHT), run_name="__main__")
    except SystemExit as stop:
        return stop.code
    return 0


def test_preflight_with_the_mock_model(tmp_path, quality_dir, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    config = demo_config(tmp_path, quality_dir, {"question_set": "pilot", "question_ids": ["100_SETA_1", "200_SETB_2"]})
    code = preflight("--model", "mock", "--methods", "full", "trunc_tail", "bm25", monkeypatch=monkeypatch, config=config)
    out = capsys.readouterr().out
    assert code == 0 and "READY" in out and "NOT READY" not in out
    assert "12 runs, 0 problems" in out  # 2 questions x 2 levels x 3 methods
    assert out.count("waited") == 4 and "placeholder answers" in out
    assert not (tmp_path / "results" / "demo_backup").exists()  # mock answers are never kept as backups


def test_preflight_reports_problems(tmp_path, quality_dir, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    config = demo_config(tmp_path, quality_dir, {"question_set": "pilot", "question_ids": ["100_SETA_1"]})
    assert preflight("--methods", "full", monkeypatch=monkeypatch, config=config) == 1  # API model, but no key
    assert "no ANTHROPIC_API_KEY" in capsys.readouterr().out

    assert preflight("--model", "mock", "--methods", "full", "no_such_method", monkeypatch=monkeypatch, config=config) == 1
    out = capsys.readouterr().out
    assert "could not be loaded" in out and "NOT READY" in out and "Full article (no compression)" in out

    bad = demo_config(tmp_path, quality_dir, {"question_set": "pilot", "question_ids": ["999_NOPE_1"]})
    assert preflight("--model", "mock", monkeypatch=monkeypatch, config=bad) == 1
    assert "FAIL  sample questions" in capsys.readouterr().out
