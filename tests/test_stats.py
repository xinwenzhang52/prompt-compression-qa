import math

from pcqa.stats import accuracy, bootstrap_ci, paired_difference, summarize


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


def paired_rec(question, article, correct):
    return {"question_id": question, "article_id": article, "correct": correct}


def test_paired_difference_counts_and_sign():
    # Five articles, each with two questions B gets right and two it gets wrong.
    a = [paired_rec(f"q{i}", f"a{i % 5}", True) for i in range(20)]
    b = [paired_rec(f"q{i}", f"a{i % 5}", i % 2 == 0) for i in range(20)]
    out = paired_difference(a, b, n_resamples=300)
    assert out["n_questions"] == 20 and out["n_articles"] == 5
    assert out["accuracy_a"] == 1.0 and out["accuracy_b"] == 0.5 and out["difference"] == 0.5
    assert out["only_a_correct"] == 10 and out["only_b_correct"] == 0
    assert out["ci_low"] > 0                      # A is reliably better
    back = paired_difference(b, a, n_resamples=300)
    assert back["difference"] == -0.5 and back["ci_high"] < 0


def test_paired_difference_uses_only_shared_questions_and_handles_ties():
    a = [paired_rec("q1", "a", True), paired_rec("q2", "a", False), paired_rec("q9", "b", True)]
    b = [paired_rec("q1", "a", True), paired_rec("q2", "a", False)]
    out = paired_difference(a, b, n_resamples=50)
    assert out["n_questions"] == 2 and out["difference"] == 0.0 and (out["ci_low"], out["ci_high"]) == (0.0, 0.0)
    assert paired_difference(a, [], n_resamples=10)["n_questions"] == 0
