"""Demo page: one question, several compression methods side by side.

    streamlit run demo/app.py

Pick a question and how much of the article to keep, choose the methods, and press Run.
The page compresses the article with each method, asks the answer model, and shows the
answers next to the tokens sent, the cost, and the time. It runs the same code as the
experiments (src/pcqa).

Every row says where it comes from: run live now, read from the saved evaluation run,
or a backup of an earlier live run (used only when a live run fails). Without
ANTHROPIC_API_KEY the page offers only the mock answer model, and says so.

Before presenting, run `python demo/preflight.py` (see demo/README.md).
"""
from __future__ import annotations

import csv
import os
import time
from html import escape

import streamlit as st

from pcqa import demo
from pcqa.answer import make_answerer
from pcqa.compressors import get_compressor, implemented
from pcqa.config import load_config, load_env, resolve
from pcqa.prompts import PROMPT_VERSION
from pcqa.tokens import get_tokenizer
from pcqa.types import LETTERS

load_env()
CONFIG = load_config(os.environ.get("PCQA_CONFIG"))
RESULTS_DIR = resolve(CONFIG["results_dir"])
PROMPT = CONFIG["answer"].get("prompt_version", PROMPT_VERSION)
FLOOR_PROMPT = demo.FLOOR_PROMPT  # the no-passage baseline uses this stricter prompt
KEPT_COLOR = "#2a78d6"
GOOD_COLOR = "#1a7f37"
BAD_COLOR = "#cf222e"
ANSWER_COLOR = "#e8590c"  # marks where the article states the answer

# Styles for the result cards and the answer marker. Sizes are in rem, so they follow
# baseFontSize in .streamlit/config.toml.
PAGE_STYLE = f"""<style>
.pcqa-cards {{display:flex; flex-wrap:wrap; gap:12px; margin:4px 0 14px}}
.pcqa-card {{flex:1 1 150px; min-width:150px; max-width:300px; padding:12px 12px 10px; border-radius:10px;
  border:1px solid rgba(128,128,128,.35); background:rgba(128,128,128,.07)}}
.pcqa-card.good {{border-top:7px solid {GOOD_COLOR}}}
.pcqa-card.bad {{border-top:7px solid {BAD_COLOR}}}
.pcqa-card.none {{border-top:7px solid rgba(128,128,128,.6)}}
.pcqa-card .name {{font-weight:700; font-size:1.08rem; line-height:1.25}}
.pcqa-card .pill {{display:inline-block; margin:6px 0 8px; padding:2px 14px; border-radius:999px; color:#fff;
  font-weight:700; font-size:1.2rem}}
.pcqa-card.good .pill {{background:{GOOD_COLOR}}}
.pcqa-card.bad .pill {{background:{BAD_COLOR}}}
.pcqa-card.none .pill {{background:rgba(128,128,128,.8)}}
.pcqa-card .line {{font-size:.9rem; line-height:1.5}}
.pcqa-card .tag {{display:inline-block; margin-top:6px; padding:0 8px; border-radius:4px; font-size:.78rem;
  font-weight:700; letter-spacing:.04em; border:1px solid rgba(128,128,128,.6)}}
.pcqa-card .tag.live {{border-color:{KEPT_COLOR}; color:{KEPT_COLOR}}}
/* Less empty space at the top, a sidebar wide enough for two method names per row, and
   controls that fit on a laptop screen without scrolling. */
[data-testid="stMainBlockContainer"] {{padding:2.2rem 3rem 4rem}}
[data-testid="stMainBlockContainer"] h1 {{font-size:2rem; padding:0.4rem 0 0.6rem}}
[data-testid="stSidebarHeader"] {{height:1.6rem; min-height:0; padding:0.2rem 0.8rem 0}}
[data-testid="stSidebarUserContent"] {{padding-bottom:1.5rem}}
[data-testid="stSidebarUserContent"] h2 {{font-size:1.25rem; padding:0.35rem 0 0.1rem}}
.st-key-headline p {{font-size:1.3rem; line-height:1.45}}
.pcqa-marker {{position:relative; height:1.5em}}
.pcqa-marker span {{position:absolute; bottom:-6px; transform:translateX(-50%); color:{ANSWER_COLOR};
  font-size:1.2rem; line-height:1}}
</style>"""

_PAGE = {"page_title": "Prompt compression for long-document QA", "layout": "wide"}
try:
    # A sidebar wide enough for two method names per row (a width in pixels needs a recent Streamlit).
    st.set_page_config(**_PAGE, initial_sidebar_state=440)
except Exception:
    st.set_page_config(**_PAGE)
st.markdown(PAGE_STYLE, unsafe_allow_html=True)


# ------------------------------------------------------------------------------ loading

@st.cache_data(show_spinner="Loading the sample questions...")
def load_samples(samples_path: str, data_dir: str):
    # The paths are arguments so that the cache is keyed on them.
    return demo.load_samples(CONFIG)


@st.cache_resource(show_spinner=False)
def load_compressor(name: str):
    params = (CONFIG.get("method_params") or {}).get(name, {})
    compressor = get_compressor(name, tokenizer=get_tokenizer(CONFIG["tokenizer"]), **params)
    compressor.ensure_setup()
    # A method that compresses through the API gets a time limit too (a summary takes 10 to 20 s).
    return demo.limit_waiting(compressor, timeout_s=90.0)


@st.cache_resource(show_spinner=False)
def load_answerer(model_key: str, prompt_version: str):
    # One retry and a time limit: a live demo should fail with a message, not hang.
    return demo.limit_waiting(make_answerer(model_key, CONFIG, prompt_version=prompt_version, max_retries=1))


@st.cache_resource(show_spinner="Reading the saved evaluation run...")
def load_eval_run(folder: str, floor_folder: str):
    runs = demo.load_eval_run(folder)
    floor = demo.load_eval_run(floor_folder).get(("no_passage", 0.0))
    if floor:
        runs[("no_passage", 0.0)] = floor
    return runs


@st.cache_resource(show_spinner="Reading the saved passages...")
def load_passages(folders: tuple[str, ...], question_ids: tuple[str, ...]):
    return demo.load_saved_passages(folders, question_ids)


@st.cache_data(show_spinner="Summarizing the saved evaluation run...")
def load_eval_summary(folder: str, floor_folder: str, ratio: float):
    return demo.eval_summary(load_eval_run(folder, floor_folder), ratio)


# ------------------------------------------------------------------------------ running

def saved_answer(eval_runs: dict, method: str, ratio: float, question_id: str) -> dict | None:
    return eval_runs.get((method, demo.effective_ratio(method, ratio)), {}).get(question_id)


def fall_back(method: str, error: BaseException, sample, ratio: float, model_key: str, eval_runs: dict,
              passages: dict) -> dict:
    """A live run failed: show a backup of an earlier live run, else the saved evaluation
    answer, else the failure. The reason is always kept and shown."""
    note = demo.explain_error(error)
    backup = demo.load_backup(demo.backup_path(RESULTS_DIR, sample.question.question_id, method, ratio, model_key))
    if backup:
        return {"method": method, "source": "backup", "answer": backup["answer"], "compressed": backup["compressed"],
                "note": note, "saved_at": backup["saved_at"]}
    saved = saved_answer(eval_runs, method, ratio, sample.question.question_id)
    if saved and model_key != "mock":
        passage = demo.saved_passage(passages, method, ratio, sample.question.question_id)
        return {"method": method, "source": "eval", "answer": saved, "compressed": passage, "note": note}
    return {"method": method, "source": "failed", "answer": None, "compressed": None, "note": note}


def run_methods(sample, ratio: float, methods: list[str], model_key: str, live_slow: bool, eval_runs: dict,
                passages: dict) -> dict:
    """Compress with each method in turn, then ask the answer model for all of them at once."""
    started = time.perf_counter()
    question_id = sample.question.question_id
    outcomes: dict[str, dict] = {}
    to_answer: list[tuple[str, dict]] = []

    with st.status("Running...", expanded=True) as status:
        for method in methods:
            if not (demo.is_fast(method) or live_slow):
                saved = saved_answer(eval_runs, method, ratio, question_id)
                if saved:
                    passage = demo.saved_passage(passages, method, ratio, question_id)
                    outcomes[method] = {"method": method, "source": "eval", "answer": saved, "compressed": passage, "note": ""}
                    status.write(f"{demo.label(method)}: read from the saved evaluation run"
                                 + ("" if passage else " (no saved passage, so no map)"))
                else:
                    outcomes[method] = {"method": method, "source": "failed", "answer": None, "compressed": None,
                                        "note": "No saved result for this question. Turn on 'Run slow methods live'."}
                continue
            status.write(
                f"{demo.label(method)}: compressing"
                + ("" if demo.is_fast(method) else " (the first run also loads its model, which can take a minute)")
            )
            try:
                compressed = demo.compress_live(load_compressor(method), sample, ratio, CONFIG["query_includes_options"])
                to_answer.append((method, compressed))
            except Exception as error:  # one method failing must not stop the others
                outcomes[method] = fall_back(method, error, sample, ratio, model_key, eval_runs, passages)

        if to_answer:
            status.write(f"Asking the answer model ({len(to_answer)} prompts at once)")
            try:
                answerer = load_answerer(model_key, PROMPT)
                floor_answerer = load_answerer(model_key, FLOOR_PROMPT)
            except Exception as error:
                for method, _ in to_answer:
                    outcomes[method] = fall_back(method, error, sample, ratio, model_key, eval_runs, passages)
                to_answer = []
        if to_answer:
            answers = demo.answer_all(answerer, sample, dict(to_answer), floor_answerer=floor_answerer)
            for method, compressed in to_answer:
                answer = answers[method]
                if isinstance(answer, Exception):
                    outcomes[method] = fall_back(method, answer, sample, ratio, model_key, eval_runs, passages)
                    continue
                outcomes[method] = {"method": method, "source": "live", "answer": answer, "compressed": compressed, "note": ""}
                if model_key != "mock":
                    try:
                        demo.save_backup(demo.backup_path(RESULTS_DIR, question_id, method, ratio, model_key), compressed, answer)
                    except OSError:
                        pass  # a backup is a convenience; never fail a run over it
        elapsed = time.perf_counter() - started
        failed = sum(o["source"] == "failed" for o in outcomes.values())
        status.update(
            label=f"Finished in {elapsed:.1f} s" + (f"; {failed} method(s) failed" if failed else ""),
            state="error" if failed == len(methods) else "complete",
            expanded=False,
        )
    return {
        "question_id": question_id, "sample_label": sample.label, "ratio": ratio, "model_key": model_key,
        "elapsed_s": elapsed, "outcomes": [outcomes[m] for m in methods],
    }


# --------------------------------------------------------------------------- formatting

SOURCE_TEXT = {
    "live": "Live",
    "eval": "Saved (evaluation run)",
    "backup": "Backup of a live run",
    "failed": "Failed",
}


def money_per_thousand(cost: float | None) -> str:
    return "n/a" if cost is None else f"${cost * 1000:.2f}"


def duration(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.1f} s"


def table_row(outcome: dict, ratio: float, question_id: str, eval_runs: dict) -> dict:
    method, answer = outcome["method"], outcome["answer"]
    source = SOURCE_TEXT[outcome["source"]]
    if outcome["source"] == "backup":
        source += f" ({outcome['saved_at']})"
    row = {"Method": demo.label(method), "Answer": "no result", "Passage tokens": "", "Cost per 1,000": "",
           "Compression": "", "Answer time": "", "Source": source, "Evaluation run": ""}
    saved = saved_answer(eval_runs, method, ratio, question_id)
    if saved and outcome["source"] != "eval":
        row["Evaluation run"] = demo.verdict(saved)
    if answer is None:
        return row
    live = outcome["source"] == "live"
    share = f" ({answer['output_tokens'] / answer['input_tokens']:.0%})" if answer["input_tokens"] else ""
    row.update({
        "Answer": demo.verdict(answer),
        "Passage tokens": f"{answer['output_tokens']:,} of {answer['input_tokens']:,}{share}",
        "Cost per 1,000": money_per_thousand(demo.total_cost(answer)),
        "Compression": duration(answer["compress_time_s"]),
        # Times in the saved evaluation run were taken under heavy parallel load; do not show them as live.
        "Answer time": f"{answer['answer_latency_s']:.2f} s" if live else "not timed",
    })
    return row


CARD_TAG = {"live": "LIVE", "eval": "SAVED RESULT", "backup": "BACKUP OF A LIVE RUN", "failed": "FAILED"}


def card_html(outcome: dict) -> str:
    """One method's result, readable from a distance: right or wrong, the letter, what it cost."""
    answer, source = outcome["answer"], outcome["source"]
    name = f"<div class='name'>{escape(demo.short_label(outcome['method']))}</div>"
    if answer is None:
        return f"<div class='pcqa-card none'>{name}<div class='pill'>No result</div></div>"
    letter = answer["predicted"] or "no letter"
    guess = " (marked as a guess)" if answer.get("unsure") and answer["predicted"] else ""
    lines = [f"Answered <b>{escape(letter)}</b>{guess}"]
    if answer["input_tokens"]:
        lines.append(f"{answer['output_tokens']:,} tokens ({answer['output_tokens'] / answer['input_tokens']:.0%})")
    cost = demo.total_cost(answer)
    if cost is not None:
        lines.append(f"{money_per_thousand(cost).replace('$', '&#36;')} per 1,000")
    tag = CARD_TAG[source] + (f" · {answer['answer_latency_s']:.2f} s" if source == "live" else "")
    return (
        f"<div class='pcqa-card {'good' if answer['correct'] else 'bad'}'>{name}"
        f"<div class='pill'>{'✓ Correct' if answer['correct'] else '✗ Wrong'}</div>"
        + "".join(f"<div class='line'>{line}</div>" for line in lines)
        + f"<div class='tag{' live' if source == 'live' else ''}'>{tag}</div></div>"
    )


def cards_html(result: dict) -> str:
    return "<div class='pcqa-cards'>" + "".join(card_html(o) for o in result["outcomes"]) + "</div>"


def headline(result: dict) -> str:
    answered = [o for o in result["outcomes"] if o["answer"] is not None]
    correct = [o for o in answered if o["answer"]["correct"]]
    text = f"**{len(correct)} of {len(result['outcomes'])} methods answered correctly.**"
    full = next((o for o in answered if o["method"] == "full"), None)
    priced = [o for o in correct if o["method"] != "full" and demo.total_cost(o["answer"]) is not None]
    if full and demo.total_cost(full["answer"]) and priced:
        best = min(priced, key=lambda o: demo.total_cost(o["answer"]))
        full_cost, best_cost = demo.total_cost(full["answer"]), demo.total_cost(best["answer"])
        change = (best_cost - full_cost) / full_cost
        text += (
            f" The cheapest correct method is {demo.label(best['method'])} at {money_per_thousand(best_cost)} "
            f"per 1,000 questions, against {money_per_thousand(full_cost)} for the full article "
            f"({change:+.0%})."
        )
    # A pair of dollar signs would be read as a formula; write them as plain characters.
    return text.replace("$", "\\$")


def mark_html(position: float | None) -> str:
    """A line across a bar at the place where the article states the answer."""
    if position is None:
        return ""
    return (
        f"<div style='position:absolute;top:0;bottom:0;left:calc({position * 100:.2f}% - 2px);width:4px;"
        f"background:{ANSWER_COLOR};box-shadow:0 0 0 1px rgba(255,255,255,0.9)'></div>"
    )


def bar_html(spans: list[tuple[float, float]], mark: float | None = None) -> str:
    """A bar for the article with the kept stretches filled in."""
    segments = "".join(
        f"<div style='position:absolute;top:0;bottom:0;left:{start * 100:.2f}%;"
        f"width:{max((end - start) * 100, 0.3):.2f}%;background:{KEPT_COLOR}'></div>"
        for start, end in spans
    )
    return (
        "<div style='position:relative;height:24px;margin:6px 0;border-radius:4px;overflow:hidden;"
        f"background:rgba(128,128,128,0.22)'>{segments}{mark_html(mark)}</div>"
    )


def density_html(density: list[float], mark: float | None = None) -> str:
    """A bar for the article where each part is as strong as the share of its words that was kept."""
    cells = "".join(
        f"<div style='flex:1;background:{KEPT_COLOR};opacity:{0 if share == 0 else 0.12 + 0.88 * share:.2f}'></div>"
        for share in density
    )
    return (
        "<div style='display:flex;position:relative;height:24px;margin:6px 0;border-radius:4px;overflow:hidden;"
        f"background:rgba(128,128,128,0.22)'>{cells}{mark_html(mark)}</div>"
    )


def map_name(outcome: dict, quote: str, word_for_word: bool) -> str:
    """The method's name for its bar, with its verdict and whether it kept the answer sentence."""
    text = f"**{demo.short_label(outcome['method'])}**"
    answer = outcome["answer"]
    if answer is None:
        return text
    text += "  \n" + (":green[✓ correct]" if answer["correct"] else ":red[✗ wrong]")
    if quote and word_for_word and outcome["compressed"] is not None:
        kept = demo.keeps_quote(outcome["compressed"]["compressed_text"], quote)
        text += " · answer " + ("kept" if kept else "**not kept**")
    return text


def show_kept_maps(result: dict, sample) -> None:
    article_text, quote = sample.article.text, sample.answer_quote
    mark = demo.quote_position(article_text, quote)
    st.subheader("Where the kept text sits in the article")
    st.caption(
        "Each bar is the article from start (left) to end (right). Blue: the text given to the model."
        + (" The orange line marks the sentence that states the answer (marked by hand for this example); "
           "\"answer kept\" means the method's passage contains that sentence."
           if mark is not None else "")
    )
    thinned = False
    if mark is not None:
        name, bar = st.columns([2, 5], vertical_alignment="center")
        name.markdown(":orange[**▼ Answer is stated here**]")
        bar.markdown(f"<div class='pcqa-marker'><span style='left:{mark * 100:.2f}%'>▼</span></div>",
                     unsafe_allow_html=True)
    for outcome in result["outcomes"]:
        name, bar = st.columns([2, 5], vertical_alignment="center")
        if outcome["compressed"] is None:
            name.markdown(map_name(outcome, "", False))
            if outcome["source"] == "failed":
                bar.caption("No map: not run.")
            else:
                bar.caption("No map: the passage was not saved for this question. Save it with "
                            "`python demo/save_passages.py`, or turn on 'Run slow methods live'.")
            continue
        text = outcome["compressed"]["compressed_text"]
        if not text.strip():
            name.markdown(map_name(outcome, quote, True))
            bar.markdown(bar_html([], mark), unsafe_allow_html=True)
            continue
        spans, whole = demo.kept_spans(article_text, text)
        if whole >= 0.9:
            name.markdown(map_name(outcome, quote, True))
            bar.markdown(bar_html(spans, mark), unsafe_allow_html=True)
            continue
        name.markdown(map_name(outcome, quote, False))
        density, lined_up = demo.kept_density(article_text, text)
        if lined_up >= 0.6:  # cut-down text lines up at 0.75 or more; rewritten text at under 0.3
            bar.markdown(density_html(density, mark), unsafe_allow_html=True)
            thinned = True
        else:
            bar.caption("No map: this method rewrites the passage in its own words.")
    if thinned:
        st.caption("Lighter blue: only some of the words in that part of the article were kept.")


def show_passages(result: dict) -> None:
    shown = [o for o in result["outcomes"] if o["compressed"] is not None]
    if not shown:
        return
    st.subheader("What the model was given")
    for tab, outcome in zip(st.tabs([demo.label(o["method"]) for o in shown]), shown):
        with tab:
            text = outcome["compressed"]["compressed_text"]
            raw = outcome["answer"]["raw_response"] if outcome["answer"] else ""
            st.caption(f"Model reply: {raw!r}" if raw else "The model returned no text.")
            source = outcome["compressed"].get("passage_source")
            if source == "eval":
                st.caption("Saved passage from the evaluation run, the one this answer was given on.")
            elif source == "demo":
                st.caption("Passage compressed again for the demo with the same method and settings "
                           "(the evaluation run did not keep its passage).")
            with st.container(height=320):
                st.text(text if text.strip() else "(no passage: the model saw only the question and the options)")


def show_result(result: dict, sample, eval_runs: dict) -> None:
    if result["model_key"] == "mock":
        st.warning("Mock answer model: the live answers below are placeholders, not model outputs. "
                   "Set ANTHROPIC_API_KEY to use the real model.")
    st.container(key="headline").markdown(headline(result))
    st.markdown(cards_html(result), unsafe_allow_html=True)
    # The picture comes before the numbers: where each method's text comes from explains its answer.
    show_kept_maps(result, sample)
    st.subheader("Details")
    rows = [table_row(o, result["ratio"], result["question_id"], eval_runs) for o in result["outcomes"]]
    st.dataframe(rows, hide_index=True, width="stretch")
    for outcome in result["outcomes"]:
        if outcome["note"] and outcome["source"] == "failed":
            st.error(f"{demo.label(outcome['method'])}: {outcome['note']}")
        elif outcome["note"]:
            st.warning(f"{demo.label(outcome['method'])} could not run live, so a saved result is shown. {outcome['note']}")
    st.caption(
        "Answer: the letter the model chose; a question mark means it marked the answer as a guess. "
        "Cost: per 1,000 questions like this one, for the answer model and any model calls made by the "
        "compression method. Answer time is shown only for live runs. "
        "Evaluation run: the saved answer to the same question from the run on the whole dev set."
        + (" The no-passage row uses a stricter prompt, as in the evaluation, because the standard prompt often "
           "draws a refusal when there is nothing to read." if any(o["method"] == demo.FLOOR_METHOD for o in result["outcomes"]) else "")
    )
    show_passages(result)


def show_eval_table(eval_runs: dict, folder: str, floor_folder: str, ratio: float) -> None:
    st.subheader(f"Every method on the whole dev set, {ratio:.0%} of the tokens kept")
    if not eval_runs:
        st.info(f"No saved evaluation run was found in {folder}.")
        return
    rows = load_eval_summary(folder, floor_folder, ratio)
    n = max(r["n_questions"] for r in rows) if rows else 0
    st.caption(
        f"Saved results of the evaluation run on {n:,} questions. Nothing in this table is run now. Passage "
        "tokens and compression time are means per question; cost is per 1,000 questions; 'No letter' is the "
        "share of replies with no answer letter, counted as wrong. The no-passage row uses a stricter prompt, "
        "because the standard one drew many refusals."
    )
    table = [
        {
            "Method": demo.label(r["method"]),
            "Accuracy": round(r["accuracy"] * 100, 1),
            "95% interval": f"{r['ci_low'] * 100:.1f} to {r['ci_high'] * 100:.1f}",
            "Passage tokens": round(r["mean_passage_tokens"]),
            "Cost per 1,000": money_per_thousand(r["mean_cost_usd"]),
            "Compression": duration(r["mean_compress_time_s"]),
            "No letter": f"{r['no_letter_rate']:.1%}",
        }
        for r in rows
        if demo.in_demo(r["method"])
    ]
    st.dataframe(
        table, hide_index=True, width="stretch", height=38 + 35 * len(table),
        column_config={"Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=100, format="%.1f%%")},
    )
    latency = RESULTS_DIR / "latency" / f"{folder_name(folder)}_summary.csv"
    if latency.exists():
        with open(latency, encoding="utf-8") as f:
            medians = [float(r["answer_s_median"]) for r in csv.DictReader(f)]
        if medians:
            st.caption(
                f"Answer time, measured separately with one call at a time: median {min(medians):.2f} to "
                f"{max(medians):.2f} s across all methods and levels. Compression lowers cost, not answer time."
            )


def folder_name(folder: str) -> str:
    """ ".../answers/eval/haiku_v2" -> "eval_haiku_v2" (the name used by the latency files)."""
    parts = folder.replace("\\", "/").rstrip("/").split("/")
    return f"{parts[-2]}_{parts[-1]}"


# --------------------------------------------------------------------------------- page

st.title("Prompt compression for long-document QA")
st.markdown(
    "Every token sent to a language model costs money. This tool shortens a long article before it is sent and "
    "shows what that does to the answer. **Pick a question, choose how much of the article to keep, and compare "
    "methods side by side**: the answer, the tokens sent, the cost, and the time."
)

try:
    question_set, samples = load_samples(CONFIG["demo"]["sample_inputs"], CONFIG["data_dir"])
except (FileNotFoundError, KeyError) as error:
    st.error(f"Data not found: {error}")
    st.info("Download the data with: python experiments/download_data.py")
    st.stop()

has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
model_keys = (list(CONFIG["answer"]["models"]) if has_key else []) + ["mock"]
eval_model = next(iter(CONFIG["answer"]["models"]))
folder = str(demo.eval_folder(RESULTS_DIR, question_set, eval_model, PROMPT))
floor_folder = str(demo.eval_folder(RESULTS_DIR, question_set, eval_model, FLOOR_PROMPT))
eval_runs = load_eval_run(folder, floor_folder)
passages = load_passages(
    tuple(str(f) for f in demo.passage_folders(RESULTS_DIR, question_set)),
    tuple(s.question.question_id for s in samples),
)

with st.sidebar:
    st.header("1. Question")
    index = st.selectbox("Question", range(len(samples)), format_func=lambda i: samples[i].label,
                         label_visibility="collapsed")
    sample = samples[index]

    st.header("2. How much to keep")
    ratio = st.select_slider(
        "Share of the article's tokens", CONFIG["retention_ratios"], value=CONFIG["retention_ratios"][0],
        format_func=lambda r: f"{r:.0%}",
    )

    st.header("3. Methods")
    live_slow = st.toggle(
        "Run slow methods live", value=False,
        help="Off: methods that load a large model or call an API for compression show their saved "
             "evaluation result. On: they run now, which can take from seconds to minutes.",
    )
    order = list(demo.METHOD_LABELS)
    # LLM summary is left out of the page for now (see demo.DEMO_EXCLUDED); its saved
    # results stay on disk for the experiments.
    offered = [
        m for m in implemented()
        if demo.in_demo(m)
        and (
            demo.is_fast(m)
            or (live_slow and (has_key or not demo.needs_api(m)))
            or saved_answer(eval_runs, m, ratio, sample.question.question_id)
        )
    ]
    offered.sort(key=lambda m: (order.index(m) if m in order else len(order), m))
    methods = st.multiselect(
        "Methods to compare", offered, default=[m for m in demo.DEFAULT_METHODS if m in offered],
        format_func=demo.short_label, label_visibility="collapsed",
    )
    # Say before the run what a live method still needs on this machine.
    for method in methods:
        if demo.is_fast(method) or live_slow:
            state, message = demo.readiness(method, has_key)
            if state == "download":
                st.warning(f"{demo.short_label(method)}: {message}")
            elif state == "missing":
                st.warning(f"{demo.short_label(method)} cannot run live here. {message}")
    # Run sits above the answer model so that it stays on screen without scrolling the sidebar.
    run = st.button("Run", type="primary", width="stretch")
    model_key = st.selectbox("Answer model", model_keys)
    if not has_key:
        st.caption("No API key found: only the mock answer model is offered. Put ANTHROPIC_API_KEY in .env.")

    with st.expander("Setup check"):
        backups = len(list((RESULTS_DIR / "demo_backup").glob("*.json"))) if (RESULTS_DIR / "demo_backup").is_dir() else 0
        st.markdown(
            f"- API key: {'found' if has_key else 'not found'}\n"
            f"- Sample questions: {len(samples)} loaded\n"
            f"- Saved evaluation run: {len(eval_runs)} result files\n"
            f"- Saved passages for these questions: {sum(demo.in_demo(m) for m, _ in passages)} method and level pairs\n"
            f"- Backups of live runs: {backups}"
        )
        st.markdown("**Running each method live on this machine**")
        st.markdown("\n".join(
            f"- {demo.short_label(m)}: {demo.readiness(m, has_key)[1]}"
            for m in sorted(implemented(), key=lambda m: (order.index(m) if m in order else len(order), m))
            if demo.in_demo(m)
        ))

try_tab, eval_tab = st.tabs(["Try a question", "Results on the whole dev set"])

with try_tab:
    st.markdown(f"#### {sample.question.text}")
    gold = sample.question.options[LETTERS.index(sample.question.gold)]
    st.markdown(f"Correct answer: **{sample.question.gold}. {gold}**")
    with st.expander(f"All four options, from \"{sample.article.title.strip()}\""):
        st.markdown("\n".join(f"- {letter}. {option}" for letter, option in zip(LETTERS, sample.question.options)))
    if sample.look_for:
        st.info(f"What to look for: {sample.look_for}")

    if run and not methods:
        st.warning("Pick at least one method.")
    elif run:
        st.session_state["result"] = run_methods(sample, ratio, methods, model_key, live_slow, eval_runs, passages)

    result = st.session_state.get("result")
    if result is None:
        st.markdown("Press **Run** in the sidebar to compress the article and ask the model.")
    elif result["question_id"] != sample.question.question_id:
        st.markdown("Press **Run** to try this question.")
    else:
        if result["ratio"] != ratio:
            st.caption(f"Showing the last run, at {result['ratio']:.0%} kept. Press Run to update.")
        show_result(result, sample, eval_runs)

with eval_tab:
    show_eval_table(eval_runs, folder, floor_folder, ratio)
