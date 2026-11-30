"""Check the demo before presenting: run every sample question through the live system.

    python demo/preflight.py                  # all sample questions, default methods, all levels
    python demo/preflight.py --model mock     # no API calls: checks data and compression only
    python demo/preflight.py --methods bm25 embedding --ratios 0.25

It runs exactly what the page runs when you press Run, prints one line per method with
the answer and the time, and compares each answer with the saved evaluation run. Each
successful run is also saved as a backup, which the page shows (clearly marked) if a
live run fails during the presentation. The exit code is 1 if anything failed.

The answer model is not fully deterministic, so a few answers can differ from the
evaluation run. A difference is reported, not counted as a failure.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

from pcqa import demo
from pcqa.answer import make_answerer
from pcqa.compressors import get_compressor
from pcqa.config import load_config, load_env, resolve
from pcqa.prompts import PROMPT_VERSION
from pcqa.tokens import get_tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=list(demo.DEFAULT_METHODS))
    parser.add_argument("--ratios", type=float, nargs="+", help="default: retention_ratios from the config")
    parser.add_argument("--model", help="a model key from the config, or 'mock' (default: the first model in the config)")
    parser.add_argument("--config", default=os.environ.get("PCQA_CONFIG"))
    args = parser.parse_args()

    load_env()
    config = load_config(args.config)
    results_dir = resolve(config["results_dir"])
    ratios = args.ratios or config["retention_ratios"]
    model_key = args.model or next(iter(config["answer"]["models"]))
    prompt = config["answer"].get("prompt_version", PROMPT_VERSION)
    problems: list[str] = []

    print("Setup")
    try:
        question_set, samples = demo.load_samples(config)
    except (FileNotFoundError, KeyError) as error:
        print(f"  FAIL  sample questions: {error}\n        Download the data with: python experiments/download_data.py")
        return 1
    print(f"  ok    {len(samples)} sample questions from the '{question_set}' set")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if model_key != "mock" and not has_key:
        print("  FAIL  no ANTHROPIC_API_KEY (put it in .env), or pass --model mock to check everything else")
        return 1
    print(f"  ok    answer model: {model_key}" + ("" if model_key != "mock" else " (placeholder answers, no API calls)"))
    eval_runs = demo.load_eval_run(demo.eval_folder(results_dir, question_set, next(iter(config["answer"]["models"])), prompt))
    print(f"  {'ok  ' if eval_runs else 'note'}  saved evaluation run: {len(eval_runs)} result files")

    compressors = {}
    for method in args.methods:
        try:
            params = (config.get("method_params") or {}).get(method, {})
            compressor = get_compressor(method, tokenizer=get_tokenizer(config["tokenizer"]), **params)
            compressor.ensure_setup()
            compressors[method] = compressor
            print(f"  ok    {demo.label(method)} loaded in {compressor.setup_time_s:.1f} s")
        except Exception as error:
            problems.append(f"{demo.label(method)} could not be loaded")
            print(f"  FAIL  {demo.label(method)}: {demo.explain_error(error)}")
    try:
        answerer = demo.limit_waiting(make_answerer(model_key, config, max_retries=1))
        floor_answerer = demo.limit_waiting(
            make_answerer(model_key, config, prompt_version=demo.FLOOR_PROMPT, max_retries=1)
        )
    except Exception as error:
        print(f"  FAIL  answer model: {demo.explain_error(error)}")
        return 1

    waits, cost, differences, runs = [], 0.0, 0, 0
    for sample in samples:
        for ratio in ratios:
            print(f"\n{sample.label}, {ratio:.0%} kept")
            started = time.perf_counter()
            compressed = {}
            for method, compressor in compressors.items():
                try:
                    compressed[method] = demo.compress_live(compressor, sample, ratio, config["query_includes_options"])
                except Exception as error:
                    problems.append(f"{sample.label}, {ratio:.0%}, {demo.label(method)}: compression failed")
                    print(f"  FAIL  {demo.label(method):<42} {demo.explain_error(error)}")
            answers = demo.answer_all(answerer, sample, compressed, floor_answerer=floor_answerer)
            waits.append(time.perf_counter() - started)
            for method, answer in answers.items():
                runs += 1
                if isinstance(answer, Exception):
                    problems.append(f"{sample.label}, {ratio:.0%}, {demo.label(method)}: answer failed")
                    print(f"  FAIL  {demo.label(method):<42} {demo.explain_error(answer)}")
                    continue
                saved = eval_runs.get((method, demo.effective_ratio(method, ratio)), {}).get(sample.question.question_id)
                note = ""
                if saved and model_key != "mock":
                    same = saved["correct"] == answer["correct"]
                    differences += not same
                    note = "same as the evaluation run" if same else f"DIFFERS from the evaluation run ({demo.verdict(saved)})"
                print(f"  ok    {demo.label(method):<42} {demo.verdict(answer):<18} "
                      f"compress {answer['compress_time_s'] * 1000:6.0f} ms  answer {answer['answer_latency_s']:5.2f} s  {note}")
                cost += demo.total_cost(answer) or 0.0
                if model_key != "mock":
                    demo.save_backup(demo.backup_path(results_dir, sample.question.question_id, method, ratio, model_key),
                                     compressed[method], answer)
            print(f"        waited {waits[-1]:.1f} s for this question")

    print("\nSummary")
    print(f"  {runs} runs, {len(problems)} problems, {differences} answers that differ from the evaluation run")
    if waits:
        print(f"  waiting time per press of Run: median {statistics.median(waits):.1f} s, longest {max(waits):.1f} s")
    if model_key != "mock":
        print(f"  API cost of this check: ${cost:.4f}")
        print(f"  backups saved in {results_dir / 'demo_backup'}")
    for problem in problems:
        print(f"  PROBLEM  {problem}")
    print("  READY" if not problems else "  NOT READY: fix the problems above and run this again")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
