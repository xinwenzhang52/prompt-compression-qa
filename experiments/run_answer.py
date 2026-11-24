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
import datetime as dt
import json
import sys

from pcqa.answer import make_answerer
from pcqa.config import load_config, load_env, resolve
from pcqa.data import load_quality
from pcqa.io import answers_path, compressed_path, read_jsonl, validate_answer, validate_compressed, write_jsonl
from pcqa.pipeline import answer_question
from pcqa.prompts import PROMPT_VERSION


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

        n_new = n_correct = n_unparsed = 0
        for record in todo:
            answer = answer_question(answerer, questions[record["question_id"]], record)
            # Append one line at a time so that an interrupted run loses nothing.
            n_new += write_jsonl(target, [validate_answer(answer)], append=True)
            n_correct += answer["correct"]
            n_unparsed += answer["predicted"] is None
        print(
            f"{target.relative_to(results_dir)}: {n_new} new answers "
            f"({n_correct} correct, {n_unparsed} without a clear answer), {len(done)} already present"
        )
        if n_new and n_unparsed == n_new:
            print(
                "  warning: no reply could be read as A-D. Check the answer settings in the config "
                "(max_tokens may be too small while thinking is on) and look at raw_response."
            )
        if n_new:
            settings = {k: v for k, v in config["answer"].items() if k != "models"}
            meta = {
                "method": args.method,
                "target_ratio": ratio,
                "question_set": args.question_set,
                "model_key": args.model,
                "model_id": answerer.model_id,
                "prompt_version": PROMPT_VERSION,
                "answer_settings": settings if args.model != "mock" else {},
                "prices": config["answer"]["models"].get(args.model, {}),
                "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
            target.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
