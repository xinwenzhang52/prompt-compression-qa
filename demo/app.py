"""Interactive demo: pick a question, a method, and a retention level; see the
compressed passage, the model's answer, and the measured tokens, time, and cost.

    streamlit run demo/app.py

It runs the same code as the experiments (src/pcqa). Without ANTHROPIC_API_KEY it
offers only the mock answer model, and says so on the page.
"""
from __future__ import annotations

import json
import os

import streamlit as st

from pcqa.answer import make_answerer
from pcqa.compressors import API_COMPRESSION_METHODS, FIXED_RATIOS, get_compressor, implemented
from pcqa.config import load_config, load_env, resolve
from pcqa.data import load_quality, select_questions
from pcqa.io import validate_answer, validate_compressed
from pcqa.pipeline import answer_question, compress_question
from pcqa.prompts import format_options
from pcqa.tokens import get_tokenizer

load_env()
CONFIG = load_config(os.environ.get("PCQA_CONFIG"))


@st.cache_data(show_spinner="Loading sample questions...")
def load_samples(samples_path: str, data_dir: str):
    # The paths are arguments so that the cache is keyed on them.
    spec = json.loads(resolve(samples_path).read_text(encoding="utf-8"))
    split = CONFIG["question_sets"][spec["question_set"]]["split"]
    articles = load_quality(split, resolve(data_dir))
    return select_questions(articles, spec["question_ids"])


@st.cache_resource(show_spinner="Loading the compression method...")
def load_compressor(name: str):
    params = (CONFIG.get("method_params") or {}).get(name, {})
    compressor = get_compressor(name, tokenizer=get_tokenizer(CONFIG["tokenizer"]), **params)
    compressor.ensure_setup()
    return compressor


st.set_page_config(page_title="Prompt compression for long-document QA", layout="wide")
st.title("Prompt compression for long-document QA")

try:
    samples = load_samples(CONFIG["demo"]["sample_inputs"], CONFIG["data_dir"])
except FileNotFoundError as error:
    st.error(f"Data not found: {error}")
    st.stop()

has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
model_keys = (list(CONFIG["answer"]["models"]) if has_key else []) + ["mock"]

with st.sidebar:
    st.header("Settings")
    index = st.selectbox(
        "Question",
        range(len(samples)),
        format_func=lambda i: f"{samples[i][0].title[:30]}: {samples[i][1].text[:60]}",
    )
    methods = [name for name in implemented() if has_key or name not in API_COMPRESSION_METHODS]
    method = st.selectbox("Compression method", methods)
    if method in FIXED_RATIOS:
        ratio = FIXED_RATIOS[method]
    else:
        ratio = st.select_slider("Tokens to keep", CONFIG["retention_ratios"], value=0.5)
    model_key = st.selectbox("Answer model", model_keys)
    if not has_key:
        st.caption("Set ANTHROPIC_API_KEY to use a real answer model.")
    if method in API_COMPRESSION_METHODS:
        st.caption("This compressor uses the Claude API and incurs a separate summarization charge.")
    run = st.button("Run", type="primary")

article, question = samples[index]
st.subheader(question.text)
st.text(format_options(question))

if run:
    try:
        with st.spinner("Compressing..."):
            compressed = validate_compressed(
                compress_question(
                    load_compressor(method), article, question, ratio, CONFIG["query_includes_options"]
                )
            )
        with st.spinner("Asking the answer model..."):
            answer = validate_answer(answer_question(make_answerer(model_key, CONFIG), question, compressed))
    except Exception as error:  # show the problem on the page instead of crashing the session
        st.error(f"Run failed: {type(error).__name__}: {error}")
        st.stop()

    if model_key == "mock":
        st.warning("Mock answer model: the answer below is a placeholder, not a model output.")

    predicted = answer["predicted"] or "no clear answer"
    verdict = "correct" if answer["correct"] else "wrong"
    if answer.get("unsure"):
        verdict += "; the model marked it as a guess because the passage lacked the evidence"
    st.markdown(f"**Model answer:** {predicted} ({verdict}; the right answer is {answer['gold']})")

    cols = st.columns(4)
    cols[0].metric("Tokens kept", f"{compressed['output_tokens']:,} of {compressed['input_tokens']:,}")
    cols[1].metric("Compression time", f"{compressed['compress_time_s'] * 1000:.0f} ms")
    cols[2].metric("Answer latency", f"{answer['answer_latency_s']:.2f} s")
    total_cost = None if answer["answer_cost_usd"] is None else answer["answer_cost_usd"] + answer["aux_cost_usd"]
    cols[3].metric("Cost", "n/a" if total_cost is None else f"${total_cost:.5f}")

    with st.expander("Compressed passage", expanded=True):
        st.text(compressed["compressed_text"])
