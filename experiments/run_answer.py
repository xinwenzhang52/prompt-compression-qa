"""Step 2: answer the questions of a compressed file and save answer records.

    python experiments/run_answer.py --method trunc_head --set pilot --model mock
    python experiments/run_answer.py --method trunc_head --set pilot --model haiku

Reads results/compressed/<set>/<method>_r<ratio>.jsonl and writes
results/answers/<set>/<model>/<method>_r<ratio>.jsonl. Safe to re-run: questions that
already have an answer in the output file are skipped.

`--model mock` needs no API key and makes no API call.
"""
from __future__ import annotations

import argparse
import sys

from pcqa.answer import make_answerer
from pcqa.config import load_config, load_env, resolve
from pcqa.data import load_quality
from pcqa.io import answers_path, compressed_path, read_jsonl, validate_answer, validate_compressed, write_jsonl
from pcqa.pipeline import answer_question


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True)
    parser.add_argument("--set", dest="question_set", default="pilot")
    parser.add_argument("--model", required=True, help="a model key from the config, or 'mock'")
    parser.add_argument("--ratios", type=float, nargs="+", help="default: retention_ratios from the config")
    parser.add_argument("--limit", type=int, help="only the first N questions (for quick checks)")
    parser.add_argument("--config")
    args = parser.parse_args()

    load_env()
    config = load_config(args.config)
    ratios = [1.0] if args.method == "full" else (args.ratios or config["retention_ratios"])
    results_dir = resolve(config["results_dir"])

    spec = config["question_sets"][args.question_set]
    questions = {
        q.question_id: q for a in load_quality(spec["split"], resolve(config["data_dir"])) for q in a.questions
    }
    answerer = make_answerer(args.model, config)

    for ratio in ratios:
        source = compressed_path(results_dir, args.question_set, args.method, ratio)
        if not source.exists():
            sys.exit(f"{source} not found. Run run_compress.py first.")
        target = answers_path(results_dir, args.question_set, args.model, args.method, ratio)
        done = {r["question_id"] for r in read_jsonl(target)} if target.exists() else set()

        compressed = [validate_compressed(r) for r in read_jsonl(source)]
        if args.limit:
            compressed = compressed[: args.limit]
        todo = [r for r in compressed if r["question_id"] not in done]

        n_new = 0
        for record in todo:
            answer = answer_question(answerer, questions[record["question_id"]], record)
            # Append one line at a time so that an interrupted run loses nothing.
            n_new += write_jsonl(target, [validate_answer(answer)], append=True)
        print(f"{target.relative_to(results_dir)}: {n_new} new answers, {len(done)} already present")


if __name__ == "__main__":
    main()
