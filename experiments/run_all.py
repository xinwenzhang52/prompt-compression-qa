"""Run several methods end to end with one command: compress (if not done yet),
answer, and summarize.

    python experiments/run_all.py --methods bm25 bm25_fixed embedding embedding_fixed
    python experiments/run_all.py --model mock                 # local compressors, no API calls

The full-article baseline, the no-passage baseline, and head truncation are always
added, so the summary has something to compare against. Ratios run in the order given (default: from the config),
so the first ratio is finished for all methods before the next one starts.

Safe to stop and re-run: existing compressed files are kept, and questions that already
have an answer are skipped.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from pcqa.compressors import API_COMPRESSION_METHODS, FIXED_RATIOS, implemented
from pcqa.config import load_config, resolve
from pcqa.io import compressed_path

HERE = Path(__file__).resolve().parent
BASELINES = ["trunc_head"]


def run(script: str, *args: str) -> None:
    command = [sys.executable, str(HERE / script), *args]
    print("\n$ python experiments/" + script + " " + " ".join(args), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", help="default: every implemented local compressor")
    parser.add_argument("--ratios", type=float, nargs="+", help="default: retention_ratios from the config")
    parser.add_argument("--set", dest="question_set", default="pilot")
    parser.add_argument("--model", default="haiku", help="a model key from the config, or 'mock'")
    parser.add_argument("--workers", type=int, help="questions sent to the answer model at a time")
    parser.add_argument("--config")
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = resolve(config["results_dir"])
    ratios = args.ratios or config["retention_ratios"]
    ready = set(implemented())
    methods = [m for m in (args.methods or sorted(ready - API_COMPRESSION_METHODS)) if m not in FIXED_RATIOS]
    unknown = [m for m in methods if m not in ready]
    if unknown:
        sys.exit(f"not implemented yet: {', '.join(unknown)}")
    if args.model == "mock" and API_COMPRESSION_METHODS.intersection(methods):
        parser.error("the selected compressor uses the API; run run_answer.py to mock answers for existing summaries")
    methods = [m for m in BASELINES if m not in methods] + methods
    extra = ["--config", args.config] if args.config else []
    common = ["--set", args.question_set, *extra]

    def step(method: str, ratio: float) -> None:
        ratio_args = [] if method in FIXED_RATIOS else ["--ratios", str(ratio)]
        if method in API_COMPRESSION_METHODS or not compressed_path(results_dir, args.question_set, method, ratio).exists():
            run("run_compress.py", "--method", method, *ratio_args, *common)
        worker_args = ["--workers", str(args.workers)] if args.workers else []
        run("run_answer.py", "--method", method, *ratio_args, "--model", args.model, *worker_args, *common)

    for method, ratio in FIXED_RATIOS.items():  # full article and no passage: the two ends
        step(method, ratio)
    for ratio in ratios:
        for method in methods:
            step(method, ratio)
    run("evaluate.py", *common)


if __name__ == "__main__":
    main()
