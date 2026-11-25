"""Fix a question set: N whole articles of a split, with all their questions.

    python experiments/make_question_set.py --split train --n-articles 25 --seed 11 \
        --exclude data/pilot_question_ids.json --out data/tune_question_ids.json
    python experiments/make_question_set.py --split dev --n-articles 40 --seed 13 \
        --out data/eval_core_question_ids.json

Whole articles are taken because the confidence intervals resample articles. The choice
depends only on the seed. `--exclude` leaves out every article that has a question in
the given list.
"""
from __future__ import annotations

import argparse
import json
import random

from pcqa.config import load_config, resolve
from pcqa.data import load_question_ids, load_quality


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True)
    parser.add_argument("--n-articles", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--exclude", nargs="*", default=[], help="question list files whose articles are left out")
    parser.add_argument("--description", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    articles = load_quality(args.split, resolve(load_config()["data_dir"]))
    excluded_ids = {qid for path in args.exclude for qid in load_question_ids(resolve(path))}
    pool = [a for a in articles if not any(q.question_id in excluded_ids for q in a.questions)]
    chosen = sorted(random.Random(args.seed).sample(pool, args.n_articles), key=lambda a: a.article_id)
    questions = [q for a in chosen for q in a.questions]

    payload = {
        "description": args.description,
        "dataset": "QuALITY v1.0.1 (htmlstripped)",
        "split": args.split,
        "seed": args.seed,
        "excluded": args.exclude,
        "n_articles": len(chosen),
        "n_questions": len(questions),
        "n_hard": sum(q.is_hard for q in questions),
        "article_ids": [a.article_id for a in chosen],
        "question_ids": [q.question_id for q in questions],
    }
    out = resolve(args.out)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {payload['n_questions']} questions from {payload['n_articles']} articles, "
          f"{payload['n_hard']} hard")


if __name__ == "__main__":
    main()
