"""Step 4: compare methods and draw the figures for one question set.

    python experiments/analyze.py --set pilot
    python experiments/analyze.py --set eval --prompt v2

Reads results/answers/<set>/<model>_<prompt>/ and writes to
results/analysis/<set>_<model>_<prompt>/:

    summary.csv                 one row per method and ratio (same as evaluate.py)
    paired.csv                  question-by-question comparisons with article-level CIs
    oracle.csv                  best single method vs. picking the right method per question
    accuracy_vs_retention.png   accuracy against the share of tokens actually kept
    accuracy_vs_cost.png        accuracy against total cost per 1,000 questions

The CSV files are the table view of the figures. No API calls.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

from pcqa.compressors import FIXED_RATIOS
from pcqa.config import load_config, resolve
from pcqa.io import read_jsonl, validate_answer
from pcqa.prompts import PROMPT_VERSION
from pcqa.stats import paired_difference, summarize

# ---- figure style -------------------------------------------------------------------
# One hue per method family, in a fixed order, so a method keeps its color in every
# figure. Variants of a family (fixed-length chunks, tuning tags) share the hue and
# differ by line style and marker. The baselines are gray. Colors were checked for
# color-vision-deficiency separation; the CSV files carry the same numbers.
FAMILY_COLORS = {
    "trunc": "#257de0",
    "bm25": "#f47230",
    "embedding": "#00b894",
    "llmlingua2": "#f2a600",
    "longllmlingua": "#ee7fac",
    "selective_context": "#008a17",
    "summary": "#008a17",
    "hybrid": "#6a4ce2",
}
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MARKERS = ["o", "s", "^", "D", "v", "P"]


def family(method: str) -> str:
    base = method.split("-")[0]
    if base.startswith("trunc"):
        return "trunc"
    return base.removesuffix("_fixed")


def write_csv(path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_rows(by_key: dict, n_resamples: int, seed: int) -> list[dict]:
    """Each method against the full article, against head truncation at the same ratio,
    and each sentence-aligned method against its fixed-length variant."""
    rows = []

    def add(kind, a, b):
        if a in by_key and b in by_key and a != b:
            out = paired_difference(by_key[a], by_key[b], n_resamples=n_resamples, seed=seed)
            rows.append({"comparison": kind, "a": a[0], "a_ratio": a[1], "b": b[0], "b_ratio": b[1], **out})

    for method, ratio in sorted(by_key):
        if method in FIXED_RATIOS:
            continue
        add("vs full article", (method, ratio), ("full", 1.0))
        add("vs head truncation", (method, ratio), ("trunc_head", ratio))
        if not method.endswith("_fixed"):
            add("sentence-aligned vs fixed-length", (method, ratio), (method + "_fixed", ratio))
        if family(method) not in ("bm25", "embedding", "trunc"):
            add("vs BM25 selection", (method, ratio), ("bm25", ratio))
            add("vs embedding selection", (method, ratio), ("embedding", ratio))
    return rows


def oracle_rows(by_key: dict) -> list[dict]:
    """Per ratio: the best single method, and the accuracy if each question could use any
    method that answers it correctly (an upper bound for routing between methods)."""
    rows = []
    ratios = sorted({r for m, r in by_key if m not in FIXED_RATIOS})
    full = by_key.get(("full", 1.0), [])
    full_acc = sum(r["correct"] for r in full) / len(full) if full else None
    for ratio in ratios:
        methods = sorted(m for m, r in by_key if r == ratio and m not in FIXED_RATIOS)
        # A slow method may cover only part of the set (run_compress.py --only). Leave it
        # out here, so the oracle keeps using every question.
        most = max(len(by_key[(m, ratio)]) for m in methods)
        partial = [m for m in methods if len(by_key[(m, ratio)]) < most]
        methods = [m for m in methods if m not in partial]
        correct = defaultdict(set)
        questions = None
        for m in methods:
            ids = {r["question_id"] for r in by_key[(m, ratio)]}
            questions = ids if questions is None else questions & ids
            correct[m] = {r["question_id"] for r in by_key[(m, ratio)] if r["correct"]}
        if not questions:
            continue
        accs = {m: len(correct[m] & questions) / len(questions) for m in methods}
        best = max(accs, key=accs.get)
        any_correct = set().union(*correct.values()) & questions
        rows.append(
            {
                "target_ratio": ratio,
                "n_methods": len(methods),
                "n_questions": len(questions),
                "best_single_method": best,
                "best_single_accuracy": accs[best],
                "oracle_accuracy": len(any_correct) / len(questions),
                "full_article_accuracy": full_acc,
                "methods": " ".join(methods),
                "left_out_partial_coverage": " ".join(partial),
            }
        )
    return rows


def draw(rows: list[dict], out_dir, title_suffix: str) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping the figures (pip install matplotlib)")
        return []

    plt.rcParams.update(
        {
            "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECONDARY,
            "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "text.color": INK,
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
            "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        }
    )
    series = defaultdict(list)
    for r in rows:
        series[r["method"]].append(r)
    baselines = {m: series.pop(m)[0] for m in list(series) if m in FIXED_RATIOS}
    members = defaultdict(list)
    for m in sorted(series):
        members[family(m)].append(m)

    def style(method):
        position = members[family(method)].index(method)
        return dict(
            color=FAMILY_COLORS.get(family(method), INK_SECONDARY),
            linestyle="-" if position == 0 else (0, (4, 2)),
            marker=MARKERS[position % len(MARKERS)],
            linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
            solid_capstyle="round", solid_joinstyle="round",
        )

    most = max(r["n_questions"] for r in rows)

    def legend_label(method):
        n = max(r["n_questions"] for r in series[method])
        return method if n == most else f"{method} ({n:,} questions)"

    written = []
    specs = [
        ("accuracy_vs_retention.png", "actual_ratio", "Share of tokens kept (measured)", lambda v: v * 100, "{:.0f}%"),
        ("accuracy_vs_cost.png", "mean_total_cost_usd", "Total cost per 1,000 questions (USD)", lambda v: v * 1000, "${:.2f}"),
    ]
    for filename, key, xlabel, scale, tick in specs:
        if any(r[key] is None for r in rows):
            print(f"skipping {filename}: some rows have no {key}")
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in sorted(series, key=lambda m: (list(FAMILY_COLORS).index(family(m)) if family(m) in FAMILY_COLORS else 99, m)):
            points = sorted(series[method], key=lambda r: r[key])
            xs = [scale(r[key]) for r in points]
            ys = [r["accuracy"] * 100 for r in points]
            lows = [(r["accuracy"] - r["ci_low"]) * 100 for r in points]
            highs = [(r["ci_high"] - r["accuracy"]) * 100 for r in points]
            st = style(method)
            ax.errorbar(xs, ys, yerr=[lows, highs], fmt="none", ecolor=st["color"], elinewidth=1, alpha=0.45, capsize=0)
            ax.plot(xs, ys, label=legend_label(method), **st)
        if key == "actual_ratio":
            for name, label, dash in (("full", "full article", "-"), ("no_passage", "no passage", (0, (2, 2)))):
                if name in baselines:
                    y = baselines[name]["accuracy"] * 100
                    ax.axhline(y, color=INK_SECONDARY, linewidth=1.5, linestyle=dash, label=f"{label} ({y:.0f}%)")
            ax.set_xlim(0, 100)
        else:
            if "full" in baselines:
                b = baselines["full"]
                ax.plot([scale(b[key])], [b["accuracy"] * 100], marker="*", markersize=14, color=INK_SECONDARY,
                        markeredgecolor="white", markeredgewidth=1.5, linestyle="none", label="full article")
            ax.set_xlim(left=0, right=max(scale(r[key]) for r in rows) * 1.08)
        ax.xaxis.set_major_formatter(lambda v, _: tick.format(v))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy")
        n = max(r["n_questions"] for r in rows)
        ax.set_title(f"Accuracy by {'tokens kept' if key == 'actual_ratio' else 'cost'}", loc="left", fontsize=13, color=INK, pad=22)
        ax.text(0, 1.03, f"{title_suffix} · {n:,} questions · bars: 95% CI (articles resampled)",
                transform=ax.transAxes, fontsize=9, color=INK_SECONDARY)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, handlelength=3.4)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        written.append(filename)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="question_set", default="pilot")
    parser.add_argument("--model", default="haiku", help="model key used when the answers were made")
    parser.add_argument("--prompt", default=None, help="prompt version (default: answer.prompt_version in the config)")
    parser.add_argument("--config")
    args = parser.parse_args()

    config = load_config(args.config)
    prompt = args.prompt or config["answer"].get("prompt_version", PROMPT_VERSION)
    results_dir = resolve(config["results_dir"])
    folder = results_dir / "answers" / args.question_set / f"{args.model}_{prompt}"
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        sys.exit(f"no answer files in {folder}")

    by_key: dict[tuple, list[dict]] = {}
    for f in files:
        records = [validate_answer(r) for r in read_jsonl(f)]
        if records:
            by_key[(records[0]["method"], records[0]["target_ratio"])] = records

    boot = config["bootstrap"]
    rows = summarize([r for rs in by_key.values() for r in rs], n_resamples=boot["n_resamples"], seed=boot["seed"])
    paired = paired_rows(by_key, boot["n_resamples"], boot["seed"])
    oracle = oracle_rows(by_key)

    out_dir = results_dir / "analysis" / f"{args.question_set}_{args.model}_{prompt}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "summary.csv", rows)
    write_csv(out_dir / "paired.csv", paired)
    write_csv(out_dir / "oracle.csv", oracle)
    figures = draw(rows, out_dir, f"{args.question_set} set · {rows[0]['model']} · prompt {prompt}")

    print(f"{'comparison':<34}{'A':<18}{'B':<18}{'ratio':>6}{'A-B':>8}{'95% CI':>20}{'only A':>8}{'only B':>8}")
    for p in paired:
        flag = "" if p["ci_low"] <= 0 <= p["ci_high"] else "  *"
        ci = f"[{p['ci_low'] * 100:+.1f}, {p['ci_high'] * 100:+.1f}]"
        print(f"{p['comparison']:<34}{p['a']:<18}{p['b']:<18}{p['a_ratio']:>6.2f}{p['difference'] * 100:>+8.1f}{ci:>20}"
              f"{p['only_a_correct']:>8}{p['only_b_correct']:>8}{flag}")
    print("A-B in percentage points; * = the interval excludes 0.\n")
    for o in oracle:
        print(f"ratio {o['target_ratio']:.2f}: best single method {o['best_single_method']} "
              f"{o['best_single_accuracy'] * 100:.1f}%, oracle over {o['n_methods']} methods "
              f"{o['oracle_accuracy'] * 100:.1f}% ({o['n_questions']} questions)")
    for o in oracle:
        if o["left_out_partial_coverage"]:
            print(f"ratio {o['target_ratio']:.2f}: not in the oracle (fewer questions): {o['left_out_partial_coverage']}")
    if oracle:
        print("The oracle is an upper bound and is optimistic: with forced-choice answers, some of the\n"
              "extra correct answers are lucky guesses by one of the methods.")
    print(f"\nwrote {out_dir}: summary.csv, paired.csv, oracle.csv" + "".join(f", {f}" for f in figures))


if __name__ == "__main__":
    main()
