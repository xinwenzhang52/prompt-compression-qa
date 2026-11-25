import math

from pcqa.stats import accuracy, bootstrap_ci, summarize


def rec(article, correct, hard=False, cost=0.001, model="m", method="x", ratio=0.5):
    return {
        "article_id": article, "correct": correct, "is_hard": hard, "model": model, "method": method,
        "prompt_version": "v2",
        "target_ratio": ratio, "input_tokens": 1000, "output_tokens": 500, "compress_time_s": 0.2,
        "aux_cost_usd": 0.0, "api_input_tokens": 520, "answer_latency_s": 1.0, "answer_cost_usd": cost,
        "predicted": "A",
    }


RECORDS = [rec(f"a{i % 5}", i % 3 != 0, hard=i % 2 == 0) for i in range(30)]


def test_accuracy():
    assert accuracy(RECORDS) == 20 / 30
    assert math.isnan(accuracy([]))


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    lo, hi = bootstrap_ci(RECORDS, n_resamples=500, seed=1)
    assert lo <= accuracy(RECORDS) <= hi
    assert (lo, hi) == bootstrap_ci(RECORDS, n_resamples=500, seed=1)


def test_bootstrap_ci_is_degenerate_when_everything_is_correct():
    assert bootstrap_ci([rec("a", True), rec("b", True)], n_resamples=100) == (1.0, 1.0)


def test_summarize_groups_and_reports_end_to_end_numbers():
    rows = summarize(RECORDS + [rec("a0", True, method="y")], n_resamples=200)
    assert [(r["method"], r["n_questions"]) for r in rows] == [("x", 30), ("y", 1)]
    row = rows[0]
    assert row["n_articles"] == 5
    assert row["actual_ratio"] == 0.5
    assert math.isclose(row["mean_end_to_end_latency_s"], 1.2)
    assert math.isclose(row["mean_total_cost_usd"], 0.001)
    assert row["unparsed_rate"] == 0.0


def test_cost_is_missing_if_any_record_has_no_cost():
    rows = summarize([rec("a", True), rec("b", False, cost=None)], n_resamples=50)
    assert rows[0]["mean_total_cost_usd"] is None


def test_unsure_rate_is_reported_only_when_recorded():
    with_flag = [{**rec("a", True), "unsure": True}, {**rec("b", False), "unsure": False}]
    assert summarize(with_flag, n_resamples=50)[0]["unsure_rate"] == 0.5
    assert summarize([rec("a", True)], n_resamples=50)[0]["unsure_rate"] is None  # older files


def test_prompt_versions_are_summarized_separately():
    old = {**rec("a", True), "prompt_version": "v1"}
    rows = summarize([old, rec("a", False)], n_resamples=50)
    assert [(r["prompt_version"], r["accuracy"]) for r in rows] == [("v1", 1.0), ("v2", 0.0)]
