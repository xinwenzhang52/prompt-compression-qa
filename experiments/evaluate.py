"""Step 3: summarize all answer files of a question set.

    python experiments/evaluate.py --set pilot

Prints one row per (model, prompt version, method, target ratio) and writes
results/summary_<set>.csv.
Confidence intervals come from a document-level bootstrap (see src/pcqa/stats.py).
"""
from __future__ import annotations

import argparse
import csv
import sys

from pcqa.config import load_config, resolve
from pcqa.io import read_jsonl, validate_answer
from pcqa.stats import summarize


def fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="question_set", default="pilot")
    parser.add_argument("--config")
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = resolve(config["results_dir"])
    files = sorted((results_dir / "answers" / args.question_set).glob("*/*.jsonl"))
    if not files:
        sys.exit(f"no answer files under {results_dir / 'answers' / args.question_set}")

    records = [validate_answer(r) for f in files for r in read_jsonl(f)]
    rows = summarize(records, n_resamples=config["bootstrap"]["n_resamples"], seed=config["bootstrap"]["seed"])

    out = results_dir / f"summary_{args.question_set}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    header = (
        f"{'model':<18}{'pv':<4}{'method':<18}{'ratio':>6}{'n':>6}{'acc':>7}{'95% CI':>16}{'hard':>7}"
        f"{'unsure':>8}{'no ltr':>8}{'kept':>7}{'cmp ms':>9}{'e2e s':>8}{'$/q':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        ci = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        print(
            f"{r['model']:<18}{r['prompt_version']:<4}{r['method']:<18}{r['target_ratio']:>6.2f}{r['n_questions']:>6}"
            f"{r['accuracy']:>7.3f}{ci:>16}{r['accuracy_hard']:>7.3f}"
            f"{fmt(r['unsure_rate'], '>8.3f'):>8}{r['unparsed_rate']:>8.3f}{r['actual_ratio']:>7.3f}"
            f"{r['mean_compress_time_s'] * 1000:>9.1f}{r['mean_end_to_end_latency_s']:>8.2f}"
            f"{fmt(r['mean_total_cost_usd'], '>10.5f'):>10}"
        )
    print("\nunsure = answers marked '?' (prompt v2); no ltr = replies with no letter, counted as wrong.")
    print(f"\nwrote {out}")
    if any(r["model"] == "mock" for r in rows):
        print("note: rows with model 'mock' are pipeline checks, not results.")


if __name__ == "__main__":
    main()
