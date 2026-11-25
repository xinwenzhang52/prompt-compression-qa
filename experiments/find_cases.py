"""Error analysis: did the evidence survive compression, and example questions.

    python experiments/find_cases.py --set eval --ratio 0.25

For every question it locates an "evidence chunk": the chunk of the article that best
matches the question together with the correct option (BM25). This is a heuristic, not
an annotation; it will sometimes point at the wrong place. It then checks, for every
method and ratio, whether that chunk is still in the compressed text, and how accuracy
differs when it is kept and when it is dropped.

Needs the compressed files of the set (results/compressed/, on the machine that ran the
experiments) and the answers. No API calls.

Writes to results/analysis/<set>_<model>_<prompt>/:
    evidence.csv        per method and ratio: evidence kept / partly kept / dropped, and accuracy in each
    cases_r<ratio>.md   example questions in four categories, for the chosen ratio and method
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict

from pcqa.compressors import FIXED_RATIOS
from pcqa.compressors.retrieval import bm25_scores, sentence_chunks
from pcqa.config import load_config, resolve
from pcqa.data import load_question_ids, load_quality, select_questions
from pcqa.io import read_jsonl
from pcqa.prompts import PROMPT_VERSION
from pcqa.tokens import get_tokenizer
from pcqa.types import LETTERS

EVIDENCE_CHUNK_TOKENS = 128


def norm(text: str) -> str:
    return " ".join(text.split())


def locate_evidence(pairs, tokenizer) -> dict[str, dict]:
    """For each question: the article chunk that best matches question + correct option."""
    evidence = {}
    chunk_cache: dict[str, list[str]] = {}
    for article, question in pairs:
        if article.article_id not in chunk_cache:
            spans = sentence_chunks(article.text, tokenizer, EVIDENCE_CHUNK_TOKENS)
            chunk_cache[article.article_id] = [norm(article.text[a:b]) for a, b in spans]
        chunks = chunk_cache[article.article_id]
        gold = question.options[LETTERS.index(question.gold)]
        scores = bm25_scores(f"{question.text} {gold}", chunks)
        best = max(range(len(chunks)), key=lambda i: (scores[i], -i)) if chunks else 0
        text = chunks[best] if chunks else ""
        evidence[question.question_id] = {
            "text": text,
            "halves": (text[: len(text) // 2], text[len(text) // 2 :]),
            "index": best,
            "n_chunks": len(chunks),
            "score": scores[best] if chunks else 0.0,
        }
    return evidence


def status(evidence: dict, compressed_text: str) -> str:
    """kept = the whole evidence chunk is present, partial = half of it, dropped = none."""
    haystack = norm(compressed_text)
    present = sum(bool(h) and h in haystack for h in evidence["halves"])
    return ("dropped", "partial", "kept")[present]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="question_set", default="eval")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--prompt", help="prompt version (default: answer.prompt_version in the config)")
    parser.add_argument("--ratio", type=float, default=0.25, help="ratio for the example questions")
    parser.add_argument("--method", default="bm25", help="method for the example questions")
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config")
    args = parser.parse_args()

    config = load_config(args.config)
    prompt = args.prompt or config["answer"].get("prompt_version", PROMPT_VERSION)
    results_dir = resolve(config["results_dir"])
    answers_dir = results_dir / "answers" / args.question_set / f"{args.model}_{prompt}"
    compressed_dir = results_dir / "compressed" / args.question_set
    if not list(answers_dir.glob("*.jsonl")):
        sys.exit(f"no answer files in {answers_dir}")
    if not list(compressed_dir.glob("*.jsonl")):
        sys.exit(f"no compressed files in {compressed_dir}. Run this on the machine that ran the experiments.")

    spec = config["question_sets"][args.question_set]
    ids = load_question_ids(resolve(spec["question_ids"])) if spec["question_ids"] else None
    pairs = select_questions(load_quality(spec["split"], resolve(config["data_dir"])), ids)
    by_id = {q.question_id: (a, q) for a, q in pairs}
    evidence = locate_evidence(pairs, get_tokenizer(config["tokenizer"]))

    answers: dict[tuple, dict] = {}
    for f in sorted(answers_dir.glob("*.jsonl")):
        records = {r["question_id"]: r for r in read_jsonl(f)}
        if records:
            first = next(iter(records.values()))
            answers[(first["method"], first["target_ratio"])] = records

    # Evidence status per method, ratio, and question. The files are read one at a time.
    kept: dict[tuple, dict] = {}
    for f in sorted(compressed_dir.glob("*.jsonl")):
        key, flags = None, {}
        for r in read_jsonl(f):
            key = (r["method"], r["target_ratio"])
            if r["question_id"] in evidence:
                flags[r["question_id"]] = status(evidence[r["question_id"]], r["compressed_text"])
        if key in answers:
            kept[key] = flags

    rows = []
    for key in sorted(kept, key=lambda k: (k[1], k[0])):
        if key[0] in FIXED_RATIOS:
            continue
        groups = defaultdict(list)
        for qid, flag in kept[key].items():
            if qid in answers[key]:
                groups[flag].append(answers[key][qid]["correct"])
        n = sum(len(v) for v in groups.values())
        row = {"method": key[0], "target_ratio": key[1], "n": n}
        for flag in ("kept", "partial", "dropped"):
            values = groups[flag]
            row[f"share_{flag}"] = len(values) / n if n else None
            row[f"accuracy_{flag}"] = sum(values) / len(values) if values else None
        rows.append(row)

    out_dir = results_dir / "analysis" / f"{args.question_set}_{args.model}_{prompt}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out_dir / "evidence.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def pct(value):
        return "    -" if value is None else f"{value * 100:5.1f}"

    print("Evidence chunk in the compressed text (share of questions, %) and accuracy in each group (%)")
    print(f"{'method':<18}{'ratio':>6}{'n':>6} |{'kept':>7}{'partial':>9}{'dropped':>9} |{'acc kept':>10}{'acc partial':>13}{'acc dropped':>13}")
    for r in rows:
        print(f"{r['method']:<18}{r['target_ratio']:>6.2f}{r['n']:>6} |{pct(r['share_kept']):>7}{pct(r['share_partial']):>9}{pct(r['share_dropped']):>9} |"
              f"{pct(r['accuracy_kept']):>10}{pct(r['accuracy_partial']):>13}{pct(r['accuracy_dropped']):>13}")
    full = answers.get(("full", FIXED_RATIOS["full"]), {})
    if full:
        print(f"full article accuracy: {sum(r['correct'] for r in full.values()) / len(full) * 100:.1f}")
    print("The evidence chunk is a BM25 guess (question + correct option), not an annotation.\n")

    # ---- example questions for one method and ratio
    main_key, trunc_key = (args.method, args.ratio), ("trunc_head", args.ratio)
    if main_key not in kept or not full:
        print(f"no examples: need answers and compressed files for {args.method} at ratio {args.ratio}, and the full article")
        return
    a_main, a_trunc = answers[main_key], answers.get(trunc_key, {})
    k_main, k_trunc = kept[main_key], kept.get(trunc_key, {})
    shared = sorted(set(a_main) & set(full) & set(k_main))

    categories = {
        f"1. {args.method} keeps the evidence that truncation loses": [
            q for q in shared
            if q in a_trunc and a_main[q]["correct"] and not a_trunc[q]["correct"] and full[q]["correct"]
            and k_main[q] == "kept" and k_trunc.get(q) == "dropped"
        ],
        "2. Compression removed the evidence": [
            q for q in shared if full[q]["correct"] and not a_main[q]["correct"] and k_main[q] == "dropped"
        ],
        "3. The evidence was kept, but the answer is still wrong": [
            q for q in shared if full[q]["correct"] and not a_main[q]["correct"] and k_main[q] == "kept"
        ],
        "4. Right after compression, wrong with the full article": [
            q for q in shared if not full[q]["correct"] and a_main[q]["correct"]
        ],
    }
    lost = [q for q in shared if full[q]["correct"] and not a_main[q]["correct"]]
    print(f"Examples for {args.method} at ratio {args.ratio} ({len(shared)} questions)")
    print(f"questions right with the full article but wrong after compression: {len(lost)}")
    for flag in ("dropped", "partial", "kept"):
        n = sum(k_main[q] == flag for q in lost)
        print(f"  evidence {flag:<8} {n:>5}  ({n / len(lost) * 100:.0f}%)" if lost else "")
    for name, qids in categories.items():
        print(f"{name}: {len(qids)}")

    compressed_main = {r["question_id"]: r for r in read_jsonl(compressed_dir / f"{args.method}_r{args.ratio:.2f}.jsonl")}
    rng = random.Random(args.seed)
    lines = [
        f"# Example questions: {args.method} at {args.ratio:.0%} retention",
        "",
        f"Set `{args.question_set}`, model `{args.model}`, prompt `{prompt}`. Chosen at random (seed {args.seed}) inside each category.",
        "The evidence chunk is a BM25 guess (question + correct option), not an annotation.",
        "",
    ]
    for name, qids in categories.items():
        lines += [f"## {name}", "", f"{len(qids)} questions in this category.", ""]
        for qid in sorted(rng.sample(qids, min(args.per_category, len(qids)))):
            article, question = by_id[qid]
            ev = evidence[qid]
            lines += [f"### `{qid}` ({'hard' if question.is_hard else 'easy'}), from \"{article.title}\"", "", f"**Question.** {question.text}", ""]
            for letter, option in zip(LETTERS, question.options):
                lines.append(f"- {letter}. {option}" + ("  **(correct)**" if letter == question.gold else ""))
            lines += ["", "| Input | Reply | Result | Evidence chunk |", "|---|---|---|---|"]
            for label, record, flag in (
                ("full article", full[qid], "kept"),
                (f"trunc_head {args.ratio:.0%}", a_trunc.get(qid), k_trunc.get(qid, "-")),
                (f"{args.method} {args.ratio:.0%}", a_main[qid], k_main[qid]),
            ):
                if record:
                    reply = record["raw_response"].replace("|", "/").replace("\n", " ")[:60]
                    lines.append(f"| {label} | `{reply}` | {'right' if record['correct'] else 'wrong'} | {flag} |")
            where = f"chunk {ev['index'] + 1} of {ev['n_chunks']} ({(ev['index'] + 0.5) / max(ev['n_chunks'], 1):.0%} into the article)"
            lines += ["", f"**Evidence chunk** ({where}): {ev['text'][:400]}{'...' if len(ev['text']) > 400 else ''}", ""]
            meta = compressed_main[qid]["meta"]
            if "selected" in meta:
                lines += [f"{args.method} kept chunks {[i + 1 for i in meta['selected']]} of {meta['n_chunks']} "
                          f"({compressed_main[qid]['output_tokens']} of {compressed_main[qid]['input_tokens']} tokens).", ""]
    path = out_dir / f"cases_r{args.ratio:.2f}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out_dir / 'evidence.csv'} and {path.name}")


if __name__ == "__main__":
    main()
