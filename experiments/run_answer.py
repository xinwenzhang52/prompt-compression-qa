"""Step 2: answer the questions of a compressed file and save answer records.

    python experiments/run_answer.py --method trunc_head --set pilot --model mock
    python experiments/run_answer.py --method trunc_head --set pilot --model haiku
    python experiments/run_answer.py --method bm25 --set eval --model haiku --workers 8

Reads results/compressed/<set>/<method>_r<ratio>.jsonl and writes
results/answers/<set>/<model>_<prompt version>/<method>_r<ratio>.jsonl. Safe to re-run:
questions that already have an answer in the output file are skipped, and questions
whose API call failed are simply tried again.

`--model mock` needs no API key and makes no API call.

`--workers N` sends N questions at a time. Use it for large runs. Calls that run at
the same time can slow each other down, so for latency numbers use `--workers 1`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from pcqa.answer import make_answerer
from pcqa.compressors import FIXED_RATIOS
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
    parser.add_argument("--workers", type=int, help="questions sent at a time (default: answer.workers in the config, or 1)")
    parser.add_argument("--prompt", help="prompt version (default: answer.prompt_version in the config)")
    parser.add_argument("--config")
    args = parser.parse_args()

    load_env()
    config = load_config(args.config)
    if args.method in FIXED_RATIOS:
        ratios = [FIXED_RATIOS[args.method]]
    else:
        ratios = args.ratios or config["retention_ratios"]
    results_dir = resolve(config["results_dir"])
    workers = max(1, args.workers or config["answer"].get("workers") or 1)

    spec = config["question_sets"][args.question_set]
    questions = {
        q.question_id: q for a in load_quality(spec["split"], resolve(config["data_dir"])) for q in a.questions
    }
    answerer = make_answerer(args.model, config, prompt_version=args.prompt)

    for ratio in ratios:
        source = compressed_path(results_dir, args.question_set, args.method, ratio)
        if not source.exists():
            sys.exit(f"{source} not found. Run run_compress.py first.")
        target = answers_path(results_dir, args.question_set, args.model, answerer.prompt_version, args.method, ratio)
        done = {r["question_id"] for r in read_jsonl(target)} if target.exists() else set()

        compressed = [validate_compressed(r) for r in read_jsonl(source)]
        if args.limit:
            compressed = compressed[: args.limit]
        todo = [r for r in compressed if r["question_id"] not in done]

        n_new = n_correct = n_unparsed = n_unsure = n_failed = 0
        first_error = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(answer_question, answerer, questions[r["question_id"]], r) for r in todo]
            for future in as_completed(futures):
                try:
                    answer = validate_answer(future.result())
                except Exception as error:  # keep going; a re-run retries the failed questions
                    n_failed += 1
                    first_error = first_error or f"{type(error).__name__}: {error}"
                    continue
                # Written one line at a time from this thread, so an interrupted run loses nothing.
                n_new += write_jsonl(target, [answer], append=True)
                n_correct += answer["correct"]
                n_unparsed += answer["predicted"] is None
                n_unsure += answer["unsure"]

        print(
            f"{target.relative_to(results_dir)}: {n_new} new answers "
            f"({n_correct} correct, {n_unsure} marked unsure, {n_unparsed} without a letter), "
            f"{len(done)} already present"
        )
        if n_failed:
            print(f"  {n_failed} calls failed and were not saved; run the same command again. First error: {first_error}")
        if n_new and n_unparsed == n_new:
            print(
                "  warning: no reply could be read as A-D. Check the answer settings in the config "
                "(max_tokens may be too small while thinking is on) and look at raw_response."
            )
        if n_new:
            settings = {k: v for k, v in config["answer"].items() if k != "models"}
            settings["prompt_version"] = answerer.prompt_version
            for key in ("thinking", "effort"):  # what was sent, if the model overrides the shared value
                settings[key] = getattr(answerer, key, settings.get(key))
            meta = {
                "method": args.method,
                "target_ratio": ratio,
                "question_set": args.question_set,
                "model_key": args.model,
                "model_id": answerer.model_id,
                "prompt_version": answerer.prompt_version,
                "answer_settings": settings if args.model != "mock" else {},
                "workers": workers,
                "prices": config["answer"]["models"].get(args.model, {}),
                "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
            target.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if n_failed and not n_new:
            sys.exit(1)


if __name__ == "__main__":
    main()
