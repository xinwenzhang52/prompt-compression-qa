"""Choose the fixed pilot question set and write data/pilot_question_ids.json.

The pilot comes from the train split: N articles, K questions each, balanced between
hard and easy questions where possible. The choice depends only on the seed.

    python experiments/make_pilot.py
"""
from __future__ import annotations

import argparse
import json
import random

from pcqa.config import load_config, resolve
from pcqa.data import load_quality


def choose(articles, n_articles: int, per_article: int, seed: int):
    rng = random.Random(seed)
    chosen = rng.sample(articles, n_articles)  # `articles` is sorted by id, so this is reproducible
    picked = []
    for article in sorted(chosen, key=lambda a: a.article_id):
        hard = [q for q in article.questions if q.is_hard]
        easy = [q for q in article.questions if not q.is_hard]
        rng.shuffle(hard)
        rng.shuffle(easy)
        # Alternate hard and easy, starting with hard on even positions overall.
        selection = []
        while len(selection) < per_article and (hard or easy):
            want_hard = (len(picked) + len(selection)) % 2 == 0
            pool = hard if (want_hard and hard) or not easy else easy
            selection.append(pool.pop())
        picked.extend(selection)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train")
    parser.add_argument("--n-articles", type=int, default=10)
    parser.add_argument("--per-article", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="data/pilot_question_ids.json")
    args = parser.parse_args()

    config = load_config()
    articles = load_quality(args.split, resolve(config["data_dir"]))
    picked = choose(articles, args.n_articles, args.per_article, args.seed)

    payload = {
        "description": "Fixed pilot set for pipeline checks and cost estimates. Not for reported results.",
        "dataset": "QuALITY v1.0.1 (htmlstripped)",
        "split": args.split,
        "seed": args.seed,
        "n_articles": len({q.article_id for q in picked}),
        "n_questions": len(picked),
        "n_hard": sum(q.is_hard for q in picked),
        "question_ids": [q.question_id for q in picked],
    }
    out = resolve(args.out)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {payload['n_questions']} questions from {payload['n_articles']} articles, "
          f"{payload['n_hard']} hard")


if __name__ == "__main__":
    main()
