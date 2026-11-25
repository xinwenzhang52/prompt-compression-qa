"""Step 1: run one compression method over a question set and save compressed records.

    python experiments/run_compress.py --method trunc_head --set pilot
    python experiments/run_compress.py --method full --set pilot          # ratio 1.0
    python experiments/run_compress.py --method no_passage --set pilot    # ratio 0.0

Writes results/compressed/<set>/<method>_r<ratio>.jsonl and a .meta.json next to it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys

from pcqa.compressors import FIXED_RATIOS, available, get_compressor
from pcqa.config import load_config, resolve
from pcqa.data import load_question_ids, load_quality, select_questions
from pcqa.io import compressed_path, validate_compressed, write_jsonl
from pcqa.pipeline import make_compressed_record
from pcqa.prompts import build_query
from pcqa.tokens import get_tokenizer


def load_pairs(config: dict, question_set: str):
    spec = config["question_sets"][question_set]
    articles = load_quality(spec["split"], resolve(config["data_dir"]))
    ids = load_question_ids(resolve(spec["question_ids"])) if spec["question_ids"] else None
    return select_questions(articles, ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=available())
    parser.add_argument("--set", dest="question_set", default="pilot")
    parser.add_argument("--ratios", type=float, nargs="+", help="default: retention_ratios from the config")
    parser.add_argument("--limit", type=int, help="only the first N questions (for quick checks)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--param", action="append", default=[], metavar="KEY=VALUE",
        help="a setting for the method, e.g. --param chunk_tokens=64 (repeatable; overrides the config)",
    )
    parser.add_argument(
        "--tag", help="suffix for the method name in records and file names, e.g. --tag c64 gives bm25-c64 "
        "(use it with --param so tuning runs do not overwrite each other)",
    )
    parser.add_argument("--config")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.method in FIXED_RATIOS:
        ratios = [FIXED_RATIOS[args.method]]
    else:
        ratios = args.ratios or config["retention_ratios"]
    include_options = config["query_includes_options"]
    results_dir = resolve(config["results_dir"])

    label = f"{args.method}-{args.tag}" if args.tag else args.method
    paths = {r: compressed_path(results_dir, args.question_set, label, r) for r in ratios}
    existing = [p for p in paths.values() if p.exists()]
    if existing and not args.overwrite:
        sys.exit(f"refusing to overwrite {existing[0]} (use --overwrite)")

    pairs = load_pairs(config, args.question_set)
    if args.limit:
        pairs = pairs[: args.limit]

    # Optional per-method settings, e.g. method_params: {bm25: {chunk_tokens: 96}} in the config.
    params = dict((config.get("method_params") or {}).get(args.method, {}))
    for item in args.param:
        key, _, value = item.partition("=")
        params[key] = json.loads(value) if value.replace(".", "", 1).isdigit() else value
    compressor = get_compressor(args.method, tokenizer=get_tokenizer(config["tokenizer"]), **params)
    compressor.ensure_setup()

    for ratio, path in paths.items():
        records = []
        per_article = {}  # question-agnostic methods: compress each article once
        for article, question in pairs:
            query = build_query(question, include_options)
            reused = False
            if compressor.question_aware:
                result = compressor.compress(article.text, query, ratio)
            elif article.article_id in per_article:
                result, reused = per_article[article.article_id], True
            else:
                result = per_article[article.article_id] = compressor.compress(article.text, query, ratio)
            record = make_compressed_record(compressor, question, ratio, query, result)
            record["method"] = label
            if reused:
                # Same text and same measured time as the first question of this article.
                record["meta"] = {**record["meta"], "reused_article_result": True}
            records.append(validate_compressed(record))

        write_jsonl(path, records)
        meta = {
            "method": label,
            "base_method": args.method,
            "target_ratio": ratio,
            "question_set": args.question_set,
            "n_records": len(records),
            "setup_time_s": compressor.setup_time_s,
            "tokenizer": compressor.tokenizer.name,
            "query_includes_options": include_options,
            "method_params": params,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        n = len(records)
        mean_ratio = sum(r["actual_ratio"] for r in records) / n
        mean_time = sum(r["compress_time_s"] for r in records) / n
        print(f"{path.name}: {n} records, actual ratio {mean_ratio:.3f}, mean compress time {mean_time * 1000:.1f} ms")


if __name__ == "__main__":
    main()
