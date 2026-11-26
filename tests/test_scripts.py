"""The experiment scripts, run end to end on synthetic data with the mock model."""
import csv
import json
import runpy
import sys
from pathlib import Path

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


def test_compression_resumes_and_reuses_article_results(config_path, tmp_path, monkeypatch, capsys):
    path = tmp_path / "results/compressed/pilot/trunc_head_r0.50.jsonl"
    args = ("run_compress.py", "--method", "trunc_head", "--ratios", "0.5")
    run(*args, "--limit", "4", monkeypatch=monkeypatch, config=config_path)
    assert len(lines(path)) == 4

    capsys.readouterr()
    run(*args, monkeypatch=monkeypatch, config=config_path)          # picks up where it stopped
    records = lines(path)
    assert len(records) == 15 and len({r["question_id"] for r in records}) == 15
    assert "(4 were already present)" in capsys.readouterr().out
    # Question-agnostic: one compression per article (3 articles), the rest reuse it.
    assert sum("reused_article_result" not in r["meta"] for r in records) == 3
    by_article = {}
    for r in records:
        by_article.setdefault(r["article_id"], set()).add((r["compressed_text"], r["compress_time_s"]))
    assert all(len(v) == 1 for v in by_article.values())

    run(*args, monkeypatch=monkeypatch, config=config_path)          # nothing left
    assert "nothing to do, 15 records already present" in capsys.readouterr().out
    assert len(lines(path)) == 15

    run(*args, "--overwrite", "--limit", "2", monkeypatch=monkeypatch, config=config_path)
    assert len(lines(path)) == 2


def test_question_aware_compression_resumes_without_reuse(config_path, tmp_path, monkeypatch):
    path = tmp_path / "results/compressed/pilot/bm25_r0.50.jsonl"
    args = ("run_compress.py", "--method", "bm25", "--ratios", "0.5")
    run(*args, "--limit", "7", monkeypatch=monkeypatch, config=config_path)
    run(*args, monkeypatch=monkeypatch, config=config_path)
    records = lines(path)
    assert len(records) == 15 and len({r["question_id"] for r in records}) == 15
    assert not any("reused_article_result" in r["meta"] for r in records)


def test_only_restricts_compression_and_can_be_extended_later(config_path, tmp_path, monkeypatch):
    core = tmp_path / "core.json"
    core.write_text(json.dumps({"question_ids": ["100_SETA_1", "200_SETB_2", "300_SETA_3"]}))
    args = ("run_all.py", "--methods", "bm25", "--ratios", "0.5", "--model", "mock")
    assert run(*args, "--only", str(core), monkeypatch=monkeypatch, config=config_path) == 0
    compressed = tmp_path / "results/compressed/pilot/bm25_r0.50.jsonl"
    answers = tmp_path / "results/answers/pilot/mock_v2/bm25_r0.50.jsonl"
    assert sorted(r["question_id"] for r in lines(compressed)) == ["100_SETA_1", "200_SETB_2", "300_SETA_3"]
    assert len(lines(answers)) == 3
    assert run(*args, monkeypatch=monkeypatch, config=config_path) == 0   # the rest, later
    assert len(lines(compressed)) == 15 and len(lines(answers)) == 15


def test_analyze_keeps_the_oracle_on_all_questions_when_a_method_covers_part(config_path, tmp_path, monkeypatch, capsys):
    core = tmp_path / "core.json"
    core.write_text(json.dumps({"question_ids": ["100_SETA_1", "200_SETB_2", "300_SETA_3"]}))
    base = ("run_all.py", "--ratios", "0.5", "--model", "mock")
    assert run(*base, "--methods", "bm25", monkeypatch=monkeypatch, config=config_path) == 0
    assert run(*base, "--methods", "trunc_tail", "--only", str(core), monkeypatch=monkeypatch, config=config_path) == 0
    capsys.readouterr()
    assert run("analyze.py", "--model", "mock", monkeypatch=monkeypatch, config=config_path) == 0
    out = capsys.readouterr().out
    assert "not in the oracle (fewer questions): trunc_tail" in out
    folder = tmp_path / "results/analysis/pilot_mock_v2"
    with open(folder / "oracle.csv") as f:
        oracle = list(csv.DictReader(f))
    assert oracle[0]["n_questions"] == "15" and oracle[0]["left_out_partial_coverage"] == "trunc_tail"
    with open(folder / "paired.csv") as f:
        paired = {(r["comparison"], r["a"]): r for r in csv.DictReader(f)}
    assert paired[("vs full article", "trunc_tail")]["n_questions"] == "3"
    assert paired[("vs head truncation", "trunc_tail")]["n_questions"] == "3"
