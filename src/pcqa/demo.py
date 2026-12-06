"""Logic behind the demo page (demo/app.py) and its check script (demo/preflight.py).

It is kept apart from the page so that it can be tested without a browser. Everything
here calls the same code as the experiments: `compress_question` and `answer_question`.

Where a result on the page can come from:

    live     compressed and answered now, on this machine
    eval     read from the saved evaluation run in results/answers (not run now); its
             passage comes from results/compressed when it was saved there
    backup   an earlier live run on this machine, shown because the live run failed
    failed   could not be run and nothing saved was found
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from pcqa.compressors import API_COMPRESSION_METHODS, FIXED_RATIOS
from pcqa.compressors.baselines import ELLIPSIS
from pcqa.config import resolve
from pcqa.data import load_quality, select_questions
from pcqa.io import read_jsonl, validate_answer, validate_compressed
from pcqa.pipeline import answer_question, compress_question
from pcqa.types import Article, Question

# Names shown on the page: a full name for tables and a short one for the method picker,
# where space is tight. A method that is not listed is shown under its own name.
METHOD_LABELS = {
    "full": "Full article (no compression)",
    "no_passage": "No passage (question only)",
    "trunc_head": "Keep the start (head truncation)",
    "trunc_tail": "Keep the end (tail truncation)",
    "trunc_headtail": "Keep both ends (head+tail truncation)",
    "bm25": "BM25 chunk selection",
    "bm25_fixed": "BM25 selection, fixed-length chunks",
    "embedding": "Embedding chunk selection",
    "embedding_fixed": "Embedding selection, fixed-length chunks",
    "llmlingua2": "LLMLingua-2",
    "longllmlingua": "LongLLMLingua",
    "selective_context": "Selective Context",
    "hybrid": "Hybrid (retrieval, then LLMLingua-2)",
    "custom": "Custom (embedding retrieval + LLMLingua-2)",
    "llm_summary": "LLM summary (question-focused)",
}
SHORT_LABELS = {
    "full": "Full article",
    "no_passage": "No passage",
    "trunc_head": "Keep the start",
    "trunc_tail": "Keep the end",
    "trunc_headtail": "Keep both ends",
    "bm25": "BM25 selection",
    "bm25_fixed": "BM25, fixed chunks",
    "embedding": "Embedding selection",
    "embedding_fixed": "Embedding, fixed chunks",
    "hybrid": "Hybrid",
    "custom": "Custom",
    "llm_summary": "LLM summary",
}

# Methods that answer within about a second of compression time, so they always run live.
FAST_METHODS = (
    "full", "no_passage", "trunc_head", "trunc_tail", "trunc_headtail",
    "bm25", "bm25_fixed", "embedding", "embedding_fixed",
)
DEFAULT_METHODS = ("full", "trunc_head", "trunc_tail", "bm25", "embedding")

# A live demo must not hang: give up on an API call after this many seconds.
API_TIMEOUT_S = 30.0

# The no-passage baseline was evaluated with this stricter prompt, because the standard
# one drew a refusal on almost half of the questions. The demo does the same.
FLOOR_METHOD = "no_passage"
FLOOR_PROMPT = "v3"


def label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def short_label(method: str) -> str:
    return SHORT_LABELS.get(method, label(method))


def is_fast(method: str) -> bool:
    return method in FAST_METHODS


def base_method(name: str) -> str:
    """ "llm_summary-single-call-target-25" -> "llm_summary" (result files may carry a tag)."""
    return name.split("-")[0]


def effective_ratio(method: str, ratio: float) -> float:
    return FIXED_RATIOS.get(method, ratio)


# ------------------------------------------------- what a method needs to run live here

_EMBEDDING = {"packages": ("sentence_transformers",), "models": ("sentence-transformers/all-MiniLM-L6-v2",)}
_LLMLINGUA2 = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
# Python packages and Hugging Face models each method loads when it runs. The model names
# repeat the defaults in src/pcqa/compressors; tests check that the two agree.
LIVE_NEEDS = {
    "embedding": _EMBEDDING,
    "embedding_fixed": _EMBEDDING,
    "selective_context": {"packages": ("torch", "transformers"), "models": ("openai-community/gpt2",)},
    "llmlingua2": {"packages": ("torch", "llmlingua"), "models": (_LLMLINGUA2,)},
    "custom": {"packages": ("torch", "transformers", "llmlingua"), "models": (_LLMLINGUA2, _EMBEDDING["models"][0])},
    "hybrid": {"packages": ("torch", "llmlingua"), "models": (_LLMLINGUA2,)},
    "longllmlingua": {"packages": ("torch", "llmlingua"), "models": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0",)},
    "llm_summary": {"packages": ("anthropic",), "models": (), "api_key": True},
}
MODEL_SIZE_GB = {
    "sentence-transformers/all-MiniLM-L6-v2": 0.1,
    "openai-community/gpt2": 0.5,
    _LLMLINGUA2: 2.2,
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 2.2,
}


def model_is_downloaded(model: str) -> bool:
    """True if the model's weights are in the local Hugging Face cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return any(isinstance(try_to_load_from_cache(model, name), str) for name in ("model.safetensors", "pytorch_model.bin"))


def readiness(method: str, has_key: bool) -> tuple[str, str]:
    """Can `method` run live on this machine right now?

    Returns a state and a sentence: "ready"; "download" (it will run, but first downloads
    a model); "missing" (a package or the API key is not there, so it cannot run).
    """
    from importlib.util import find_spec

    needs = LIVE_NEEDS.get(method)
    if needs is None:
        return "ready", "Ready. Needs no model."
    missing = [p for p in needs["packages"] if find_spec(p) is None]
    if missing:
        return "missing", f"Missing package: {', '.join(missing)}. Run: pip install -r requirements.txt"
    if needs.get("api_key") and not has_key:
        return "missing", "Needs ANTHROPIC_API_KEY in .env (this method calls the API to compress)."
    to_download = [m for m in needs["models"] if not model_is_downloaded(m)]
    if to_download:
        size = sum(MODEL_SIZE_GB.get(m, 0.0) for m in to_download)
        return "download", f"Will download {', '.join(to_download)} (about {size:.1f} GB) the first time it runs."
    if needs.get("api_key"):
        return "ready", "Ready. Calls the API to compress: about 10 to 20 seconds and a small cost per run."
    return "ready", "Ready. Model is downloaded."


# ----------------------------------------------------------------------------- samples

@dataclass(frozen=True)
class Sample:
    article: Article
    question: Question
    label: str  # short name in the question picker
    look_for: str  # one sentence on what this example shows
    answer_quote: str = ""  # the sentence of the article that states the answer, if marked for the demo


def load_samples(config: dict) -> tuple[str, list[Sample]]:
    """The questions offered on the page, in file order, and the question set they are from.

    The file lists either `samples` (question_id, label, look_for) or bare `question_ids`.
    """
    spec = json.loads(resolve(config["demo"]["sample_inputs"]).read_text(encoding="utf-8"))
    question_set = spec["question_set"]
    entries = spec.get("samples") or [{"question_id": q} for q in spec["question_ids"]]
    split = config["question_sets"][question_set]["split"]
    articles = load_quality(split, resolve(config["data_dir"]))
    pairs = {q.question_id: (a, q) for a, q in select_questions(articles, [e["question_id"] for e in entries])}
    samples = []
    for entry in entries:
        article, question = pairs[entry["question_id"]]
        samples.append(
            Sample(article, question, entry.get("label") or article.title.strip(), entry.get("look_for", ""),
                   entry.get("answer_quote", ""))
        )
    return question_set, samples


# ------------------------------------------------------------------ saved evaluation run

def eval_folder(results_dir: str | Path, question_set: str, model_key: str, prompt_version: str) -> Path:
    return Path(results_dir) / "answers" / question_set / f"{model_key}_{prompt_version}"


def load_eval_run(folder: str | Path) -> dict[tuple[str, float], dict[str, dict]]:
    """Every saved answer in a folder: {(method, ratio): {question_id: answer record}}.

    A file with a tag in its name (for example a tuning variant) is filed under the plain
    method name; if two files claim the same method and ratio, the first by name wins.
    """
    runs: dict[tuple[str, float], dict[str, dict]] = {}
    folder = Path(folder)
    if not folder.is_dir():
        return runs
    for path in sorted(folder.glob("*.jsonl")):
        stem, _, ratio_text = path.stem.rpartition("_r")
        try:
            key = (base_method(stem), float(ratio_text))
        except ValueError:
            continue
        if key in runs:
            continue
        records = {r["question_id"]: r for r in read_jsonl(path)}
        if records:
            runs[key] = records
    return runs


def eval_summary(runs: dict[tuple[str, float], dict[str, dict]], ratio: float) -> list[dict]:
    """One row per method at `ratio` (plus the fixed baselines), best accuracy first.
    Ties are listed in the order of `METHOD_LABELS`."""
    from pcqa.stats import bootstrap_ci  # numpy; only needed for this table

    rows = []
    for (method, r), by_question in runs.items():
        if r != effective_ratio(method, ratio):
            continue
        records = list(by_question.values())
        n = len(records)
        low, high = bootstrap_ci(records)
        costs = [x["answer_cost_usd"] for x in records]
        cost = None if any(c is None for c in costs) else sum(costs) / n + sum(x["aux_cost_usd"] for x in records) / n
        rows.append(
            {
                "method": method,
                "n_questions": n,
                "accuracy": sum(x["correct"] for x in records) / n,
                "ci_low": low,
                "ci_high": high,
                "mean_passage_tokens": sum(x["output_tokens"] for x in records) / n,
                "mean_cost_usd": cost,
                "mean_compress_time_s": sum(x["compress_time_s"] for x in records) / n,
                "no_letter_rate": sum(x["predicted"] is None for x in records) / n,
            }
        )
    order = list(METHOD_LABELS)
    return sorted(rows, key=lambda row: (-row["accuracy"], order.index(row["method"]) if row["method"] in order else len(order)))


# --------------------------------------------------------- methods the page leaves out

# Methods the page does not offer for now. They stay in the experiments and in the saved
# results on disk; the page only leaves them out of its lists and tables.
DEMO_EXCLUDED = frozenset({"llm_summary"})


def in_demo(method: str) -> bool:
    return base_method(method) not in DEMO_EXCLUDED


# ----------------------------------------------------------------------- saved passages

# Passages compressed again for the demo by demo/save_passages.py, for methods whose
# evaluation run did not keep its passages.
DEMO_PASSAGE_SET = "demo"


def passage_folders(results_dir: str | Path, question_set: str) -> list[Path]:
    """Where saved passages are looked for, first match wins: the passages of the
    evaluation run, then those compressed again for the demo."""
    base = Path(results_dir) / "compressed"
    return [base / question_set, base / DEMO_PASSAGE_SET]


def load_saved_passages(folders, question_ids) -> dict[tuple[str, float], dict[str, dict]]:
    """Saved compressed passages for `question_ids`: {(method, ratio): {question_id: record}}.

    Only untagged files are read (`bm25_r0.25.jsonl`, not `bm25-c64_r0.25.jsonl`): those
    are the runs the saved answers were made from. Lines for other questions are skipped
    before they are parsed, since a whole evaluation file can be large. Each record gets
    `passage_source`: "eval" if it is the evaluation run's own passage, "demo" if it was
    compressed again for the demo.
    """
    wanted = set(question_ids)
    passages: dict[tuple[str, float], dict[str, dict]] = {}
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        source = "demo" if folder.name == DEMO_PASSAGE_SET else "eval"
        for path in sorted(folder.glob("*.jsonl")):
            method, _, ratio_text = path.stem.rpartition("_r")
            if not method or base_method(method) != method:
                continue  # a tagged tuning or check run
            try:
                ratio = float(ratio_text)
            except ValueError:
                continue
            by_question = passages.setdefault((method, ratio), {})
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not any(q in line for q in wanted):
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    question_id = record.get("question_id")
                    if question_id in wanted and "compressed_text" in record and question_id not in by_question:
                        by_question[question_id] = {**record, "passage_source": source}
    return {key: value for key, value in passages.items() if value}


def saved_passage(passages: dict, method: str, ratio: float, question_id: str) -> dict | None:
    return passages.get((method, effective_ratio(method, ratio)), {}).get(question_id)


# ------------------------------------------------------------------------- running live

def compress_live(compressor, sample: Sample, ratio: float, include_options: bool) -> dict:
    return validate_compressed(
        compress_question(compressor, sample.article, sample.question, effective_ratio(compressor.name, ratio), include_options)
    )


def answer_live(answerer, sample: Sample, compressed: dict) -> dict:
    return validate_answer(answer_question(answerer, sample.question, compressed))


def answer_all(
    answerer, sample: Sample, compressed: dict[str, dict], floor_answerer=None, max_workers: int = 8
) -> dict[str, dict | Exception]:
    """Ask the answer model about every compressed passage at once.

    Returns the answer record per method, or the exception if that call failed, so one
    failed call does not lose the others. `floor_answerer`, if given, answers the
    no-passage baseline (it uses its own prompt, see `FLOOR_PROMPT`).
    """
    from concurrent.futures import ThreadPoolExecutor

    def ask(item: tuple[str, dict]) -> dict | Exception:
        method, record = item
        chosen = floor_answerer if (method == FLOOR_METHOD and floor_answerer is not None) else answerer
        try:
            return answer_live(chosen, sample, record)
        except Exception as error:  # reported per method by the caller
            return error

    if not compressed:
        return {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(compressed))) as pool:
        return dict(zip(compressed, pool.map(ask, compressed.items())))


def limit_waiting(target, timeout_s: float = API_TIMEOUT_S):
    """Make anything that holds an API client (an answerer, or a compressor that calls the
    API) give up after `timeout_s` and one retry, instead of waiting for minutes."""
    client = getattr(target, "client", None)
    if client is not None and hasattr(client, "with_options"):
        target.client = client.with_options(timeout=timeout_s, max_retries=1)
    return target


def total_cost(answer: dict) -> float | None:
    if answer.get("answer_cost_usd") is None:
        return None
    return answer["answer_cost_usd"] + (answer.get("aux_cost_usd") or 0.0)


def verdict(answer: dict) -> str:
    """ "B · correct", "C? · wrong" (the model marked a guess), "no letter · wrong"."""
    letter = answer["predicted"] or "no letter"
    if answer.get("unsure") and answer["predicted"]:
        letter += "?"
    return f"{letter} · {'correct' if answer['correct'] else 'wrong'}"


def _one_spaced(text: str) -> str:
    return " ".join(text.split())


def quote_position(article_text: str, quote: str) -> float | None:
    """Where a sentence sits in the article, as a share of its length (the middle of the sentence).
    None when there is no sentence to look for or the article does not contain it."""
    if not quote.strip() or not article_text:
        return None
    start = article_text.find(quote)
    if start >= 0:
        return (start + len(quote) / 2) / len(article_text)
    # The same words with different line breaks or spacing.
    flat_article, flat_quote = _one_spaced(article_text), _one_spaced(quote)
    start = flat_article.find(flat_quote)
    if start < 0:
        return None
    return (start + len(flat_quote) / 2) / len(flat_article)


def keeps_quote(compressed_text: str, quote: str) -> bool:
    """True when the passage contains the sentence word for word (spacing aside)."""
    return bool(quote.strip()) and _one_spaced(quote) in _one_spaced(compressed_text)


def explain_error(error: BaseException) -> str:
    """A sentence a presenter can act on, instead of a stack trace."""
    name = type(error).__name__
    if name == "AuthenticationError":
        return "The API key was rejected. Check ANTHROPIC_API_KEY in the .env file."
    if name in ("APITimeoutError", "APIConnectionError", "ConnectError", "ConnectTimeout", "ReadTimeout"):
        return "Could not reach the Anthropic API. Check the network connection, then press Run again."
    if name == "RateLimitError":
        return "The API rate limit was reached. Wait a few seconds, then press Run again."
    if name in ("OverloadedError", "InternalServerError", "APIStatusError"):
        return "The Anthropic API returned a server error. Press Run again in a moment."
    if isinstance(error, ImportError):
        return f"This method needs a package that is not installed ({error}). Run: pip install -r requirements.txt"
    if isinstance(error, (OSError, MemoryError)) and not isinstance(error, FileNotFoundError):
        return f"This method could not load its model on this machine ({name}: {error})."
    return f"{name}: {error}"


# ----------------------------------------------------------- backup of earlier live runs

def backup_path(results_dir: str | Path, question_id: str, method: str, ratio: float, model_key: str) -> Path:
    name = f"{question_id}__{method}__r{effective_ratio(method, ratio):.2f}__{model_key}.json"
    return Path(results_dir) / "demo_backup" / name


def save_backup(path: str | Path, compressed: dict, answer: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"saved_at": time.strftime("%Y-%m-%d %H:%M"), "compressed": compressed, "answer": answer}
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_backup(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_compressed(payload["compressed"])
        validate_answer(payload["answer"])
        return payload
    except (ValueError, KeyError, TypeError):
        return None  # a damaged backup file is the same as no backup


# ------------------------------------------------- where the kept text sits in the article

# Kept stretches are separated by a blank line, or by the marker head+tail truncation
# puts where the middle was removed.
_PIECE_BREAK = re.compile(r"\n\s*\n|" + re.escape(ELLIPSIS))
_MIN_LINE = 20  # shorter lines could match almost anywhere in the article


def kept_spans(article_text: str, compressed_text: str) -> tuple[list[tuple[float, float]], float]:
    """Find the pieces of `compressed_text` in the article.

    Returns the spans as fractions of the article length, merged and in order, and the
    share of the compressed text that was found word for word. Methods that keep whole
    stretches of text (truncation, chunk selection) are found completely. Methods that
    delete words inside sentences or rewrite the text are not; the caller should then
    not draw a map (a low share tells it so).
    """
    total = len(article_text)
    pieces = [p.strip() for p in _PIECE_BREAK.split(compressed_text)]
    pieces = [p for p in pieces if p]
    if not total or not pieces:
        return [], 0.0
    found: list[tuple[int, int]] = []
    matched = 0
    cursor = 0

    def locate(piece: str) -> bool:
        nonlocal matched, cursor
        at = article_text.find(piece, cursor)
        if at < 0:
            at = article_text.find(piece)  # a method may reorder what it keeps
        if at < 0:
            return False
        found.append((at, at + len(piece)))
        matched += len(piece)
        cursor = max(cursor, at + len(piece))
        return True

    for piece in pieces:
        if not locate(piece):
            # Perhaps several stretches joined by single line breaks: try them one by one.
            for line in piece.split("\n"):
                if len(line.strip()) >= _MIN_LINE:
                    locate(line.strip())
    merged: list[list[int]] = []
    for start, end in sorted(found):
        # Pieces separated only by white space (a paragraph break) are one stretch.
        if merged and not article_text[merged[-1][1] : start].strip():
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    share = matched / sum(len(p) for p in pieces)
    return [(start / total, end / total) for start, end in merged], share


def needs_api(method: str) -> bool:
    return method in API_COMPRESSION_METHODS


_WORD = re.compile(r"\w+|[^\w\s]")


def kept_density(
    article_text: str, compressed_text: str, bins: int = 100, gap: int = 20
) -> tuple[list[float], float]:
    """For methods that delete words inside sentences: how much of each part of the article is left.

    Lines the words of `compressed_text` up with the article, in order, and returns the
    share of words kept in each of `bins` equal parts of the article, plus the share of
    the compressed words that could be lined up. A low share means the text was rewritten
    rather than cut down (a summary), and a map would mislead.

    A word is lined up with an occurrence in the article only if the words after it follow
    there too, each at most `gap` words on: two of them for a small step, three when the
    step skips more than `gap` words. Requiring this keeps a common word such as "the"
    from being matched in the wrong place, which would throw off everything after it.
    Each paragraph of the compressed text is lined up on its own, and a word that is not
    found further on is looked for earlier in the article, so text that a method put in a
    different order is still found.
    """
    from bisect import bisect_left, bisect_right

    article = _WORD.findall(article_text)
    if not article:
        return [], 0.0
    where: dict[str, list[int]] = {}
    for index, word in enumerate(article):
        where.setdefault(word, []).append(index)

    def follows(at: int, words: list[str]) -> bool:
        for word in words:
            seen = where.get(word)
            if not seen:
                return False
            nxt = bisect_right(seen, at)
            if nxt == len(seen) or seen[nxt] - at > gap:
                return False
            at = seen[nxt]
        return True

    kept: set[int] = set()
    total = 0
    for piece in _PIECE_BREAK.split(compressed_text):
        words = _WORD.findall(piece)
        total += len(words)
        cursor = 0
        for k, word in enumerate(words):
            seen = where.get(word)
            if not seen:
                continue
            first = bisect_left(seen, cursor)
            for at in seen[first : first + 40]:
                step_is_small = k > 0 and at - cursor <= gap
                ahead = words[k + 1 : k + (3 if step_is_small else 4)]
                # The last words of a piece have nothing after them to check; take them only nearby.
                if follows(at, ahead) if len(ahead) >= 2 else step_is_small:
                    kept.add(at)
                    cursor = at + 1
                    break
            else:
                # Not found further on. A method may put a later part of the article first
                # (LongLLMLingua orders what it keeps by relevance), so look before the cursor.
                ahead = words[k + 1 : k + 4]
                if len(ahead) == 3:
                    for at in seen[:first][:40]:
                        if at not in kept and follows(at, ahead):
                            kept.add(at)
                            cursor = at + 1
                            break
    if not total:
        return [0.0] * bins, 0.0
    counts = [0] * bins
    sizes = [0] * bins
    for index in range(len(article)):
        sizes[index * bins // len(article)] += 1
    for index in kept:
        counts[index * bins // len(article)] += 1
    return [c / n if n else 0.0 for c, n in zip(counts, sizes)], len(kept) / total
