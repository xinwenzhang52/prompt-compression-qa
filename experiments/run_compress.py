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
from concurrent.futures import ThreadPoolExecutor, as_completed

from pcqa.compressors import CHECKPOINT_COMPRESSION_METHODS, FIXED_RATIOS, available, get_compressor
from pcqa.config import load_config, resolve
from pcqa.data import load_question_ids, load_quality, select_questions
from pcqa.io import compressed_path, read_jsonl, validate_compressed, write_jsonl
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
    parser.add_argument("--workers", type=int, help="concurrent API compressions (default: 1)")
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
    checkpoint = args.method in CHECKPOINT_COMPRESSION_METHODS
    workers = max(1, args.workers or 1)

    label = f"{args.method}-{args.tag}" if args.tag else args.method
    paths = {r: compressed_path(results_dir, args.question_set, label, r) for r in ratios}
    existing = [p for p in paths.values() if p.exists()]
    if existing and not args.overwrite and not checkpoint:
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
        meta_path = path.with_suffix(".meta.json")
        settings = {
            "method": label,
            "base_method": args.method,
            "target_ratio": ratio,
            "question_set": args.question_set,
            "tokenizer": compressor.tokenizer.name,
            "query_includes_options": include_options,
            "method_params": params,
        }
        meta = {
            **settings,
            "setup_time_s": compressor.setup_time_s,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        records = []
        done = set()
        if checkpoint:
            if path.exists() and not args.overwrite:
                previous_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                if any(previous_meta.get(key) != value for key, value in settings.items()):
                    sys.exit(f"settings for {path} cannot be verified or have changed (use a new --tag)")
                records = [validate_compressed(r) for r in read_jsonl(path)]
                done = {r["question_id"] for r in records}
                meta = previous_meta
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                write_jsonl(path, [])

        def compress_one(article, question):
            query = build_query(question, include_options)
            result = compressor.compress(article.text, query, ratio)
            record = make_compressed_record(compressor, question, ratio, query, result)
            record["method"] = label
            return validate_compressed(record)

        pending = [(article, question) for article, question in pairs if question.question_id not in done]
        n_failed = 0
        first_error = None
        if checkpoint and compressor.question_aware and workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(compress_one, article, question) for article, question in pending]
                for future in as_completed(futures):
                    try:
                        record = future.result()
                    except Exception as error:
                        n_failed += 1
                        first_error = first_error or f"{type(error).__name__}: {error}"
                        continue
                    write_jsonl(path, [record], append=True)
                    records.append(record)
                    if len(records) % 50 == 0:
                        print(f"{path.name}: {len(records)}/{len(pairs)} done", flush=True)
        else:
            per_article = {}  # question-agnostic methods: compress each article once
            for article, question in pending:
                query = build_query(question, include_options)
                reused = False
                if compressor.question_aware:
                    record = compress_one(article, question)
                elif article.article_id in per_article:
                    result, reused = per_article[article.article_id], True
                    record = make_compressed_record(compressor, question, ratio, query, result)
                else:
                    result = per_article[article.article_id] = compressor.compress(article.text, query, ratio)
                    record = make_compressed_record(compressor, question, ratio, query, result)
                record["method"] = label
                if reused:
                    # Same text and same measured time as the first question of this article.
                    record["meta"] = {**record["meta"], "reused_article_result": True}
                record = validate_compressed(record)
                if checkpoint:
                    write_jsonl(path, [record], append=True)
                records.append(record)
                if checkpoint and len(records) % 50 == 0:
                    print(f"{path.name}: {len(records)}/{len(pairs)} done", flush=True)

        if not checkpoint:
            write_jsonl(path, records)
        n = len(records)
        meta["n_records"] = n
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if not n:
            print(f"{path.name}: 0 records")
            continue
        mean_ratio = sum(r["actual_ratio"] for r in records) / n
        mean_time = sum(r["compress_time_s"] for r in records) / n
        print(f"{path.name}: {n} records, actual ratio {mean_ratio:.3f}, mean compress time {mean_time * 1000:.1f} ms")
        if n_failed:
            sys.exit(
                f"{n_failed} compressions failed and were not saved; rerun the same command. "
                f"First error: {first_error}"
            )


if __name__ == "__main__":
    main()
