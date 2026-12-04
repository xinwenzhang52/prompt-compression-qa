"""The experiment scripts, run end to end on synthetic data with the mock model."""
import csv
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments"


@pytest.fixture
def config_path(tmp_path, quality_dir):
    config = {
        "data_dir": str(quality_dir),
        "results_dir": str(tmp_path / "results"),
        "tokenizer": "regex",
        "retention_ratios": [0.25, 0.5],
        "query_includes_options": False,
        "question_sets": {"pilot": {"split": "train", "question_ids": None}},
        "answer": {"prompt_version": "v2", "workers": 1, "max_tokens": 16, "models": {}},
        "bootstrap": {"n_resamples": 100, "seed": 0},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def run(script, *args, monkeypatch, config):
    monkeypatch.setattr(sys, "argv", [script, *args, "--config", str(config)])
    try:
        runpy.run_path(str(SCRIPTS / script), run_name="__main__")
    except SystemExit as stop:
        return stop.code
    return 0


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_compress_answer_evaluate(config_path, tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    assert run("run_compress.py", "--method", "bm25", monkeypatch=monkeypatch, config=config_path) == 0
    assert run("run_answer.py", "--method", "bm25", "--model", "mock", "--workers", "4",
               monkeypatch=monkeypatch, config=config_path) == 0
    answers = lines(results / "answers/pilot/mock_v2/bm25_r0.25.jsonl")
    assert len(answers) == 15 and len({a["question_id"] for a in answers}) == 15  # every question once
    meta = json.loads((results / "answers/pilot/mock_v2/bm25_r0.25.meta.json").read_text())
    assert meta["workers"] == 4 and meta["prompt_version"] == "v2"

    # A second run adds nothing.
    capsys.readouterr()
    run("run_answer.py", "--method", "bm25", "--model", "mock", monkeypatch=monkeypatch, config=config_path)
    assert "0 new answers" in capsys.readouterr().out
    assert len(lines(results / "answers/pilot/mock_v2/bm25_r0.25.jsonl")) == 15

    assert run("evaluate.py", monkeypatch=monkeypatch, config=config_path) == 0
    out = capsys.readouterr().out
    assert "bm25" in out and "v2" in out
    assert (results / "summary_pilot.csv").read_text().count("\n") == 3  # header + two ratios


def test_llm_summary_resumes_and_counts_both_api_costs(config_path, tmp_path, monkeypatch):
    import anthropic

    config = yaml.safe_load(config_path.read_text())
    model = {"id": "test-claude", "input_usd_per_mtok": 1, "output_usd_per_mtok": 2}
    config["answer"]["models"]["haiku"] = model
    config["method_params"] = {"llm_summary": {"model": model, "expansion_retries": 1}}
    config_path.write_text(yaml.safe_dump(config))
    requests = []

    def fake_create(**request):
        requests.append(request)
        summarizing = "Summarize the article" in request["system"]
        if summarizing and len(requests) == 2:
            return SimpleNamespace(stop_reason="refusal", content=[])
        text = "relevant facts " * 200 if summarizing else "A"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
            model="test-claude",
            stop_reason="end_turn",
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(anthropic, "Anthropic", lambda **_: SimpleNamespace(
        messages=SimpleNamespace(create=fake_create)
    ))
    args = ("--method", "llm_summary", "--ratios", "0.25")
    compress_args = (*args, "--limit", "2", "--workers", "2")
    results = tmp_path / "results"
    compressed_path = results / "compressed/pilot/llm_summary_r0.25.jsonl"
    code = run("run_compress.py", *compress_args, monkeypatch=monkeypatch, config=config_path)
    assert "1 compressions failed" in code and "stop reason: refusal" in code
    first, = lines(compressed_path)
    assert run("run_compress.py", *compress_args, monkeypatch=monkeypatch, config=config_path) == 0
    compressed = lines(compressed_path)
    assert len(compressed) == 2 and compressed[0] == first and len(requests) == 3
    assert compressed[0]["question_id"] != compressed[1]["question_id"]
    assert compressed[0]["query"] in requests[0]["messages"][0]["content"]
    assert all(r["output_tokens"] == r["target_tokens"] for r in compressed)
    assert first["meta"]["summary_clipped"] and first["meta"]["summary_api_input_tokens"] == 100
    assert first["meta"]["summary_attempts"] == 1 and first["meta"]["summary_target_met"]
    assert first["aux_cost_usd"] == pytest.approx(0.00012)
    config["query_includes_options"] = True
    config_path.write_text(yaml.safe_dump(config))
    assert "settings" in run("run_compress.py", *compress_args, monkeypatch=monkeypatch, config=config_path)
    assert len(requests) == 3

    assert run("run_answer.py", *args, "--model", "haiku", monkeypatch=monkeypatch, config=config_path) == 0
    answers = lines(results / "answers/pilot/haiku_v2/llm_summary_r0.25.jsonl")
    assert len(answers) == 2 and all(a["correct"] == (a["gold"] == "A") for a in answers)
    assert all(a["answer_cost_usd"] == pytest.approx(0.00012) for a in answers)
    assert run("evaluate.py", monkeypatch=monkeypatch, config=config_path) == 0
    with (results / "summary_pilot.csv").open(newline="") as f:
        summary, = csv.DictReader(f)
    assert int(summary["n_questions"]) == 2
    assert float(summary["mean_total_cost_usd"]) == pytest.approx(0.00024)


def test_longllmlingua_compression_resumes_from_checkpoint(config_path, tmp_path, monkeypatch):
    from pcqa.compressors.longllmlingua import LongLLMLingua
    from pcqa.types import CompressionOutput

    calls = []
    fail_once = {"value": True}

    monkeypatch.setattr(LongLLMLingua, "setup", lambda self: setattr(self, "device", "cpu"))

    def fake_compress(self, document, question, target_tokens):
        calls.append(question)
        if fail_once["value"] and len(calls) == 2:
            raise RuntimeError("simulated interruption")
        return CompressionOutput(
            text=self.tokenizer.truncate(document, target_tokens),
            meta={"model_name": "test-longllmlingua", "device": "cpu"},
        )

    monkeypatch.setattr(LongLLMLingua, "_compress", fake_compress)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run("run_compress.py", "--method", "longllmlingua", "--ratios", "0.25",
            monkeypatch=monkeypatch, config=config_path)

    path = tmp_path / "results/compressed/pilot/longllmlingua_r0.25.jsonl"
    assert len(lines(path)) == 1

    fail_once["value"] = False
    assert run("run_compress.py", "--method", "longllmlingua", "--ratios", "0.25",
               monkeypatch=monkeypatch, config=config_path) == 0
    assert len(lines(path)) == 15


def test_llm_summary_expands_a_short_draft_and_combines_usage():
    from pcqa.compressors.llm_summary import QuestionFocusedSummary
    from pcqa.tokens import RegexTokenizer

    replies = iter(("brief", "relevant detail " * 11))
    requests = []

    def fake_create(**request):
        requests.append(request)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=next(replies))],
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
            model="test-claude",
            stop_reason="end_turn",
        )

    compressor = QuestionFocusedSummary(
        tokenizer=RegexTokenizer(),
        model={"id": "test-claude", "input_usd_per_mtok": 1, "output_usd_per_mtok": 2},
        minimum_target_fraction=0.8,
        expansion_retries=1,
        client=SimpleNamespace(messages=SimpleNamespace(create=fake_create)),
    )
    result = compressor.compress("article " * 100, "What matters?", 0.25)

    assert len(requests) == 2
    assert "between 20 and 25" in requests[0]["messages"][0]["content"]
    assert "previous draft was only 1" in requests[1]["messages"][0]["content"]
    assert result.output_tokens == 22 and result.target_tokens == 25
    assert result.meta["summary_attempts"] == 2
    assert result.meta["summary_target_met"]
    assert result.meta["summary_api_input_tokens"] == 200
    assert result.meta["summary_api_output_tokens"] == 20
    assert result.aux_cost_usd == pytest.approx(0.00024)


def test_llm_summary_fills_a_short_draft_from_relevant_source_text():
    from pcqa.compressors.llm_summary import QuestionFocusedSummary
    from pcqa.tokens import RegexTokenizer

    replies = iter(("brief", "brief"))

    def fake_create(**request):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=next(replies))],
            usage=SimpleNamespace(input_tokens=100, output_tokens=1),
            model="test-claude",
            stop_reason="end_turn",
        )

    compressor = QuestionFocusedSummary(
        tokenizer=RegexTokenizer(),
        model={"id": "test-claude", "input_usd_per_mtok": 1, "output_usd_per_mtok": 2},
        minimum_target_fraction=0.8,
        expansion_retries=1,
        client=SimpleNamespace(messages=SimpleNamespace(create=fake_create)),
    )
    result = compressor.compress("article " * 100, "What article details matter?", 0.5)

    assert result.output_tokens == 40  # 80% of the 50-token target
    assert result.meta["summary_target_met"]
    assert result.meta["fallback_fill_used"]
    assert result.meta["fallback_fill_tokens"] == 39
    assert result.meta["fallback_fill_sentences"] == 1


def test_llm_summary_splits_long_articles_and_allocates_the_full_budget():
    import re

    from pcqa.compressors.llm_summary import QuestionFocusedSummary
    from pcqa.tokens import RegexTokenizer

    requests = []

    def fake_create(**request):
        requests.append(request)
        prompt = request["messages"][0]["content"]
        target = int(re.search(r"between \d+ and (\d+)", prompt).group(1))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="detail " * target)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=target),
            model="test-claude",
            stop_reason="end_turn",
        )

    sentence = "One two three four five six seven eight nine ten."
    compressor = QuestionFocusedSummary(
        tokenizer=RegexTokenizer(),
        model={"id": "test-claude", "input_usd_per_mtok": 1, "output_usd_per_mtok": 2},
        minimum_target_fraction=0.8,
        chunk_tokens=35,
        client=SimpleNamespace(messages=SimpleNamespace(create=fake_create)),
    )
    result = compressor.compress(" ".join([sentence] * 12), "What matters?", 0.5)

    assert result.meta["summary_chunks"] > 1
    assert len(requests) == result.meta["summary_chunks"]
    assert sum(chunk["target_tokens"] for chunk in result.meta["summary_chunk_details"]) == result.target_tokens
    assert result.output_tokens == result.target_tokens
    assert result.meta["summary_target_met"]
    assert all(chunk["target_met"] for chunk in result.meta["summary_chunk_details"])


def test_run_all_mock_does_not_start_api_compression(config_path, monkeypatch):
    assert run("run_all.py", "--methods", "llm_summary", "--model", "mock",
               monkeypatch=monkeypatch, config=config_path) == 2


def test_failed_calls_are_reported_and_retried_on_the_next_run(config_path, tmp_path, monkeypatch, capsys):
    from pcqa.answer import MockAnswerer

    run("run_compress.py", "--method", "trunc_head", "--ratios", "0.5", monkeypatch=monkeypatch, config=config_path)
    real = MockAnswerer.answer

    def flaky(self, context, question):
        if question.question_id.endswith("_2"):
            raise RuntimeError("rate limited")
        return real(self, context, question)

    monkeypatch.setattr(MockAnswerer, "answer", flaky)
    capsys.readouterr()
    code = run("run_answer.py", "--method", "trunc_head", "--ratios", "0.5", "--model", "mock", "--workers", "3",
               monkeypatch=monkeypatch, config=config_path)
    out = capsys.readouterr().out
    path = tmp_path / "results/answers/pilot/mock_v2/trunc_head_r0.50.jsonl"
    assert code == 0 and "calls failed" in out and "rate limited" in out
    assert len(lines(path)) == 9  # 15 questions, 6 of them end in _2

    monkeypatch.setattr(MockAnswerer, "answer", real)
    run("run_answer.py", "--method", "trunc_head", "--ratios", "0.5", "--model", "mock",
        monkeypatch=monkeypatch, config=config_path)
    assert len(lines(path)) == 15


def test_tagged_tuning_runs_do_not_overwrite_each_other(config_path, tmp_path, monkeypatch):
    for size in ("16", "32"):
        assert run("run_compress.py", "--method", "bm25", "--ratios", "0.5", "--param", f"chunk_tokens={size}",
                   "--tag", f"c{size}", monkeypatch=monkeypatch, config=config_path) == 0
    small = lines(tmp_path / "results/compressed/pilot/bm25-c16_r0.50.jsonl")
    large = lines(tmp_path / "results/compressed/pilot/bm25-c32_r0.50.jsonl")
    assert small[0]["method"] == "bm25-c16" and small[0]["meta"]["chunk_tokens"] == 16
    assert large[0]["method"] == "bm25-c32" and large[0]["meta"]["chunk_tokens"] == 32
    assert run("run_answer.py", "--method", "bm25-c16", "--ratios", "0.5", "--model", "mock",
               monkeypatch=monkeypatch, config=config_path) == 0


def test_run_all_adds_both_baselines(config_path, tmp_path, monkeypatch):
    assert run("run_all.py", "--methods", "bm25", "--ratios", "0.5", "--model", "mock", "--workers", "2",
               monkeypatch=monkeypatch, config=config_path) == 0
    produced = sorted(p.name for p in (tmp_path / "results/answers/pilot/mock_v2").glob("*.jsonl"))
    assert produced == ["bm25_r0.50.jsonl", "full_r1.00.jsonl", "no_passage_r0.00.jsonl", "trunc_head_r0.50.jsonl"]
    empty = lines(tmp_path / "results/compressed/pilot/no_passage_r0.00.jsonl")[0]
    assert empty["compressed_text"] == "" and empty["output_tokens"] == 0 and empty["target_ratio"] == 0.0


def test_analyze_writes_tables_and_a_figure(config_path, tmp_path, monkeypatch, capsys):
    run("run_all.py", "--methods", "bm25", "bm25_fixed", "--model", "mock", monkeypatch=monkeypatch, config=config_path)
    capsys.readouterr()
    assert run("analyze.py", "--model", "mock", monkeypatch=monkeypatch, config=config_path) == 0
    out = capsys.readouterr().out
    folder = tmp_path / "results/analysis/pilot_mock_v2"
    assert {"summary.csv", "paired.csv", "oracle.csv"} <= {p.name for p in folder.iterdir()}
    paired = (folder / "paired.csv").read_text()
    assert "sentence-aligned vs fixed-length" in paired and "vs full article" in paired and "vs head truncation" in paired
    assert "oracle over 3 methods" in out  # trunc_head, bm25, bm25_fixed
    pytest.importorskip("matplotlib")
    assert (folder / "accuracy_vs_retention.png").stat().st_size > 10_000
    assert not (folder / "accuracy_vs_cost.png").exists()  # the mock model has no cost


def test_find_cases_reports_evidence_and_writes_examples(config_path, tmp_path, monkeypatch, capsys):
    run("run_all.py", "--methods", "bm25", "--ratios", "0.25", "--model", "mock", monkeypatch=monkeypatch, config=config_path)
    capsys.readouterr()
    assert run("find_cases.py", "--set", "pilot", "--model", "mock", "--ratio", "0.25",
               monkeypatch=monkeypatch, config=config_path) == 0
    out = capsys.readouterr().out
    folder = tmp_path / "results/analysis/pilot_mock_v2"
    table = (folder / "evidence.csv").read_text().splitlines()
    assert table[0].startswith("method,target_ratio,n,share_kept") and len(table) == 3  # bm25 and trunc_head
    shares = [float(x) for x in table[1].split(",")[3:9:2]]
    assert abs(sum(shares) - 1.0) < 1e-9  # kept + partial + dropped cover every question
    assert "Evidence chunk in the compressed text" in out and "not an annotation" in out
    cases = (folder / "cases_r0.25.md").read_text()
    assert cases.startswith("# Example questions: bm25 at 25% retention") and cases.count("\n## ") == 4


def test_measure_latency_interleaves_and_resumes(config_path, tmp_path, monkeypatch, capsys):
    run("run_all.py", "--methods", "bm25", "--ratios", "0.5", "--model", "mock", monkeypatch=monkeypatch, config=config_path)
    capsys.readouterr()
    assert run("measure_latency.py", "--set", "pilot", "--n", "6", "--model", "mock",
               monkeypatch=monkeypatch, config=config_path) == 0
    out = capsys.readouterr().out
    records = lines(tmp_path / "results/latency/pilot_mock_v2.jsonl")
    assert len(records) == 6 * 4  # 6 questions x (full, no_passage, trunc_head, bm25)
    assert len({r["question_id"] for r in records}) == 6
    assert "e2e - full" in out and "no retries" in out
    summary = (tmp_path / "results/latency/pilot_mock_v2_summary.csv").read_text().splitlines()
    assert len(summary) == 5
    run("measure_latency.py", "--set", "pilot", "--n", "6", "--model", "mock", monkeypatch=monkeypatch, config=config_path)
    assert len(lines(tmp_path / "results/latency/pilot_mock_v2.jsonl")) == 24  # nothing measured twice


def test_prompt_override_writes_to_its_own_folder(config_path, tmp_path, monkeypatch):
    run("run_compress.py", "--method", "no_passage", monkeypatch=monkeypatch, config=config_path)
    assert run("run_answer.py", "--method", "no_passage", "--model", "mock", "--prompt", "v3",
               monkeypatch=monkeypatch, config=config_path) == 0
    answers = lines(tmp_path / "results/answers/pilot/mock_v3/no_passage_r0.00.jsonl")
    assert len(answers) == 15 and {a["prompt_version"] for a in answers} == {"v3"}
    meta = json.loads((tmp_path / "results/answers/pilot/mock_v3/no_passage_r0.00.meta.json").read_text())
    assert meta["prompt_version"] == "v3" and meta["answer_settings"] == {}
