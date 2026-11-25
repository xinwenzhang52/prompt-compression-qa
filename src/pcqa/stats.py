"""Accuracy with document-level bootstrap confidence intervals.

Questions about the same article are not independent, so the bootstrap resamples
articles (not questions).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


def accuracy(records: Iterable[dict]) -> float:
    flags = [r["correct"] for r in records]
    return float(np.mean(flags)) if flags else float("nan")


def bootstrap_ci(records: Iterable[dict], n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile confidence interval for accuracy, resampling articles with replacement."""
    correct: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for r in records:
        correct[r["article_id"]] += int(r["correct"])
        total[r["article_id"]] += 1
    if not total:
        return float("nan"), float("nan")
    ids = sorted(total)
    c = np.array([correct[i] for i in ids], dtype=float)
    n = np.array([total[i] for i in ids], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_resamples, len(ids)))
    samples = c[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _mean(values: list) -> float | None:
    """Mean, or None if any value is missing (so partial costs are never reported)."""
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values))


def summarize(records: Iterable[dict], n_resamples: int = 2000, seed: int = 0) -> list[dict]:
    """One row per (model, prompt_version, method, target_ratio)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["model"], r["prompt_version"], r["method"], r["target_ratio"])].append(r)
    rows = []
    for (model, prompt_version, method, ratio), rs in sorted(groups.items()):
        lo, hi = bootstrap_ci(rs, n_resamples=n_resamples, seed=seed)
        hard = [r for r in rs if r["is_hard"]]
        easy = [r for r in rs if not r["is_hard"]]
        answer_cost = _mean([r["answer_cost_usd"] for r in rs])
        rows.append(
            {
                "model": model,
                "prompt_version": prompt_version,
                "method": method,
                "target_ratio": ratio,
                "n_questions": len(rs),
                "n_articles": len({r["article_id"] for r in rs}),
                "accuracy": accuracy(rs),
                "ci_low": lo,
                "ci_high": hi,
                "accuracy_hard": accuracy(hard),
                "accuracy_easy": accuracy(easy),
                "actual_ratio": float(np.mean([r["output_tokens"] / r["input_tokens"] for r in rs])),
                "mean_compressed_tokens": float(np.mean([r["output_tokens"] for r in rs])),
                "mean_api_input_tokens": _mean([r["api_input_tokens"] for r in rs]),
                "mean_compress_time_s": float(np.mean([r["compress_time_s"] for r in rs])),
                "mean_answer_latency_s": float(np.mean([r["answer_latency_s"] for r in rs])),
                "mean_end_to_end_latency_s": float(
                    np.mean([r["compress_time_s"] + r["answer_latency_s"] for r in rs])
                ),
                "mean_total_cost_usd": (
                    None if answer_cost is None else answer_cost + float(np.mean([r["aux_cost_usd"] for r in rs]))
                ),
                # Replies with no letter at all (refusals). Counted as wrong.
                "unparsed_rate": float(np.mean([r["predicted"] is None for r in rs])),
                # Prompt v2: answers marked "?" (the passage lacked the evidence). None for older files.
                "unsure_rate": (
                    float(np.mean([r["unsure"] for r in rs])) if all("unsure" in r for r in rs) else None
                ),
            }
        )
    return rows
