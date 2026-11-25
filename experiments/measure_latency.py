"""Measure answer latency cleanly: one call at a time, no retries, methods interleaved.

    python experiments/measure_latency.py --set eval --n 100

The large runs use parallel calls, and their latencies are distorted by rate limits and
retries. This script takes N questions and, for each one, calls the answer model once
per method and ratio in a random order, so that every configuration sees the same
questions under the same conditions. It reuses the compressed files of the set.

Writes results/latency/<set>_<model>_<prompt>.jsonl (one line per call) and
..._summary.csv. Safe to stop and re-run. Costs about $0.008 per question on Haiku 5.5
with the full article, three ratios, and five methods.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict

import numpy as np

from pcqa.answer import make_answerer
from pcqa.compressors import FIXED_RATIOS
from pcqa.config import load_config, load_env, resolve
from pcqa.data import load_question_ids, load_quality, select_questions
from pcqa.io import read_jsonl, write_jsonl


def summarize(records: list[dict], seed: int = 0, n_resamples: int = 2000) -> list[dict]:
    """Per method and ratio: latency statistics, and the paired difference to the full article."""
    by_key = defaultdict(dict)
    for r in records:
        by_key[(r["method"], r["target_ratio"])][r["question_id"]] = r
    full = by_key.get(("full", FIXED_RATIOS["full"]), {})
    rng = np.random.default_rng(seed)
    rows = []
    for (method, ratio), recs in sorted(by_key.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        answer = np.array([r["answer_latency_s"] for r in recs.values()])
        total = np.array([r["answer_latency_s"] + r["compress_time_s"] for r in recs.values()])
        row = {
            "method": method,
            "target_ratio": ratio,
            "n": len(recs),
            "mean_api_input_tokens": float(np.mean([r["api_input_tokens"] or 0 for r in recs.values()])),
            "compress_ms_mean": float(np.mean([r["compress_time_s"] for r in recs.values()]) * 1000),
            "answer_s_median": float(np.median(answer)),
            "answer_s_mean": float(answer.mean()),
            "answer_s_p90": float(np.quantile(answer, 0.9)),
            "end_to_end_s_median": float(np.median(total)),
            "end_to_end_s_mean": float(total.mean()),
            "vs_full_s_mean": None, "vs_full_ci_low": None, "vs_full_ci_high": None,
        }
        common = sorted(set(recs) & set(full))
        if common and (method, ratio) != ("full", FIXED_RATIOS["full"]):
            diff = np.array(
                [recs[q]["answer_latency_s"] + recs[q]["compress_time_s"] - full[q]["answer_latency_s"] for q in common]
            )
            samples = diff[rng.integers(0, len(diff), size=(n_resamples, len(diff)))].mean(axis=1)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            row.update(vs_full_s_mean=float(diff.mean()), vs_full_ci_low=float(lo), vs_full_ci_high=float(hi))
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="question_set", default="eval")
    parser.add_argument("--n", type=int, default=100, help="number of questions")
    parser.add_argument("--methods", nargs="+", help="default: every method with compressed files for the set")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--prompt", help="prompt version (default: answer.prompt_version in the config)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config")
    args = parser.parse_args()

    load_env()
    config = load_config(args.config)
    results_dir = resolve(config["results_dir"])
    files = sorted((results_dir / "compressed" / args.question_set).glob("*.jsonl"))
    if not files:
        sys.exit(f"no compressed files for set {args.question_set!r}; run run_compress.py or run_all.py first")

    spec = config["question_sets"][args.question_set]
    ids = load_question_ids(resolve(spec["question_ids"])) if spec["question_ids"] else None
    pairs = select_questions(load_quality(spec["split"], resolve(config["data_dir"])), ids)
    questions = {q.question_id: q for _, q in pairs}
    rng = random.Random(args.seed)
    sample = rng.sample(sorted(questions), min(args.n, len(questions)))
    wanted = set(sample)

    # Keep only the sampled questions of each compressed file (the files are large).
    compressed: dict[tuple, dict] = {}
    for f in files:
        kept = {r["question_id"]: r for r in read_jsonl(f) if r["question_id"] in wanted}
        if kept:
            first = next(iter(kept.values()))
            if not args.methods or first["method"] in args.methods:
                compressed[(first["method"], first["target_ratio"])] = kept

    answerer = make_answerer(args.model, config, prompt_version=args.prompt, max_retries=0)
    out = results_dir / "latency" / f"{args.question_set}_{args.model}_{answerer.prompt_version}.jsonl"
    done = {(r["question_id"], r["method"], r["target_ratio"]) for r in read_jsonl(out)} if out.exists() else set()

    n_new = n_failed = 0
    first_error = None
    for i, qid in enumerate(sample, 1):
        keys = [k for k in compressed if qid in compressed[k]]
        rng.shuffle(keys)  # a different order for every question, so no method always goes first
        for method, ratio in keys:
            if (qid, method, ratio) in done:
                continue
            record = compressed[(method, ratio)][qid]
            try:
                answer = answerer.answer(record["compressed_text"], questions[qid])
            except Exception as error:  # with retries off, a rate-limit error lands here
                n_failed += 1
                first_error = first_error or f"{type(error).__name__}: {error}"
                continue
            n_new += write_jsonl(
                out,
                [{
                    "question_id": qid, "article_id": record["article_id"], "method": method, "target_ratio": ratio,
                    "model": answerer.model_id, "prompt_version": answerer.prompt_version,
                    "answer_latency_s": answer.latency_s, "compress_time_s": record["compress_time_s"],
                    "api_input_tokens": answer.api_input_tokens,
                }],
                append=True,
            )
        if i % 10 == 0 or i == len(sample):
            print(f"{i}/{len(sample)} questions, {n_new} new calls, {n_failed} failed", flush=True)
    if n_failed:
        print(f"{n_failed} calls failed and were not saved; run again to retry them. First error: {first_error}")
    if not out.exists():
        sys.exit("nothing was measured")

    rows = summarize(list(read_jsonl(out)), seed=args.seed)
    summary = out.with_name(out.stem + "_summary.csv")
    with open(summary, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'method':<18}{'ratio':>6}{'n':>5}{'tokens':>8}{'cmp ms':>8}{'answer s (median/mean/p90)':>30}{'e2e median':>12}{'e2e - full (mean, 95% CI)':>32}")
    for r in rows:
        stats = f"{r['answer_s_median']:.2f} / {r['answer_s_mean']:.2f} / {r['answer_s_p90']:.2f}"
        if r["vs_full_s_mean"] is None:
            versus = "-"
        else:
            versus = f"{r['vs_full_s_mean']:+.3f} [{r['vs_full_ci_low']:+.3f}, {r['vs_full_ci_high']:+.3f}]"
        print(f"{r['method']:<18}{r['target_ratio']:>6.2f}{r['n']:>5}{r['mean_api_input_tokens']:>8.0f}{r['compress_ms_mean']:>8.1f}"
              f"{stats:>30}{r['end_to_end_s_median']:>12.2f}{versus:>32}")
    print("e2e = compression time + answer latency. One call at a time, no retries, methods interleaved.")
    print(f"\nwrote {out} and {summary.name}")


if __name__ == "__main__":
    main()
