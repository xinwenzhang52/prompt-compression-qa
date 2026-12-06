"""Save the compressed passages of the slow methods for the demo's sample questions.

    python demo/save_passages.py                          # every slow method that still lacks a passage
    python demo/save_passages.py --methods llmlingua2 custom --ratios 0.25

With 'Run slow methods live' off, the page shows a slow method's saved evaluation answer,
and also its passage and the map of what it kept, if that passage is saved. It looks
first in the evaluation run's output (results/compressed/<set>/), then in what this
script writes (results/compressed/demo/).

The evaluation run kept its passages for some methods only. This script compresses the
sample questions again with the same method and settings, for every method and level
that has a saved answer but no saved passage. It calls no API and costs nothing, but it
loads each method's model, so it takes a few minutes. Run it once before presenting.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from pcqa import demo
from pcqa.compressors import get_compressor, implemented
from pcqa.config import load_config, resolve
from pcqa.io import compressed_path, read_jsonl, write_jsonl
from pcqa.prompts import PROMPT_VERSION
from pcqa.tokens import get_tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", help="default: every slow method with a saved answer but no passage")
    parser.add_argument("--ratios", type=float, nargs="+", help="default: retention_ratios from the config")
    parser.add_argument("--overwrite", action="store_true", help="compress again even if a passage is saved")
    parser.add_argument("--config", default=os.environ.get("PCQA_CONFIG"))
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = resolve(config["results_dir"])
    ratios = args.ratios or config["retention_ratios"]
    question_set, samples = demo.load_samples(config)
    question_ids = [s.question.question_id for s in samples]
    prompt = config["answer"].get("prompt_version", PROMPT_VERSION)
    eval_runs = demo.load_eval_run(demo.eval_folder(results_dir, question_set, next(iter(config["answer"]["models"])), prompt))
    passages = demo.load_saved_passages(demo.passage_folders(results_dir, question_set), question_ids)

    slow = [m for m in implemented() if not demo.is_fast(m) and demo.in_demo(m) and not demo.needs_api(m)]
    methods = args.methods or slow
    problems: list[str] = []
    for method in methods:
        todo = [
            (sample, ratio)
            for ratio in ratios
            for sample in samples
            if eval_runs.get((method, demo.effective_ratio(method, ratio)), {}).get(sample.question.question_id)
            and (args.overwrite or not demo.saved_passage(passages, method, ratio, sample.question.question_id))
        ]
        if not todo:
            print(f"ok    {demo.label(method)}: nothing to do (passages saved, or no saved answers to match)")
            continue
        try:
            params = (config.get("method_params") or {}).get(method, {})
            compressor = get_compressor(method, tokenizer=get_tokenizer(config["tokenizer"]), **params)
            compressor.ensure_setup()
        except Exception as error:
            problems.append(f"{demo.label(method)} could not be loaded: {demo.explain_error(error)}")
            print(f"FAIL  {problems[-1]}")
            continue
        print(f"      {demo.label(method)}: {len(todo)} passages to compress")
        new: dict[float, list[dict]] = {}
        for sample, ratio in todo:
            started = time.perf_counter()
            try:
                record = demo.compress_live(compressor, sample, ratio, config["query_includes_options"])
            except Exception as error:
                problems.append(f"{demo.label(method)}, {sample.label}, {ratio:.0%}: {demo.explain_error(error)}")
                print(f"FAIL  {problems[-1]}")
                continue
            new.setdefault(demo.effective_ratio(method, ratio), []).append(record)
            print(f"ok    {demo.label(method)}, {ratio:.0%}, {sample.label}  ({time.perf_counter() - started:.1f} s)")
        for ratio, records in new.items():
            path = compressed_path(results_dir, demo.DEMO_PASSAGE_SET, method, ratio)
            kept = {r["question_id"]: r for r in read_jsonl(path)} if path.exists() else {}
            kept.update({r["question_id"]: r for r in records})
            write_jsonl(path, kept.values())
            print(f"      saved {len(records)} to {path}")

    print("\nDone. Restart the page (or press C, then Rerun) so it reads the new passages." if not problems
          else "\nProblems:\n" + "\n".join(f"  {p}" for p in problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
