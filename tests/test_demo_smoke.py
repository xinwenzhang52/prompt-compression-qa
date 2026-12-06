"""The demo page, driven without a browser: it loads, runs several methods side by side,
says where each result comes from, and keeps working when one part fails."""
import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("streamlit")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from pcqa import demo  # noqa: E402
from pcqa.compressors import get_compressor  # noqa: E402
from pcqa.data import load_quality  # noqa: E402
from pcqa.types import AnswerOutput  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "demo" / "app.py"
QUESTION = "100_SETA_1"
FAST = ["full", "trunc_head", "bm25"]


class StubAnswerer:
    """Stands in for the API model: always right, with a price and a latency."""

    model_id = "stub-model"
    prompt_version = "v2"

    def answer(self, context, question):
        return AnswerOutput(predicted=question.gold, raw_response=question.gold, api_input_tokens=100,
                            api_output_tokens=1, latency_s=0.02, cost_usd=0.0001 + len(context) / 1e7)


def saved_record(question_id: str, method: str, ratio: float, correct: bool = True) -> dict:
    return {
        "question_id": question_id, "article_id": question_id.split("_")[0], "method": method, "target_ratio": ratio,
        "model": "stub-model", "prompt_version": "v2", "predicted": "B" if correct else "C", "gold": "B",
        "correct": correct, "is_hard": False, "input_tokens": 800, "output_tokens": round(800 * ratio),
        "compress_time_s": 1.5, "aux_cost_usd": 0.0, "api_input_tokens": 300, "api_output_tokens": 1,
        "answer_latency_s": 2.0, "answer_cost_usd": 0.00004, "raw_response": "B", "unsure": False,
    }


@pytest.fixture
def demo_config(tmp_path, quality_dir, monkeypatch):
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps({
        "question_set": "pilot",
        "samples": [
            {"question_id": QUESTION, "label": "First example", "look_for": "Compare the bars."},
            {"question_id": "200_SETB_2"},
        ],
    }))
    config = {
        "data_dir": str(quality_dir),
        "results_dir": str(tmp_path / "results"),
        "tokenizer": "regex",
        "retention_ratios": [0.25, 0.5, 0.75],
        "query_includes_options": False,
        "question_sets": {"pilot": {"split": "train", "question_ids": None}},
        "answer": {"max_tokens": 16, "temperature": None, "models": {"haiku": {"id": "x"}}},
        "bootstrap": {"n_resamples": 100, "seed": 0},
        "demo": {"sample_inputs": str(samples)},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("PCQA_CONFIG", str(path))
    # Keep the tests independent of a developer's ignored project .env file.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    st.cache_data.clear()
    st.cache_resource.clear()
    yield path
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def with_api_model(demo_config, monkeypatch):
    """An API key is set and the API model is replaced by a stub."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("pcqa.answer.make_answerer", lambda key, config, **kwargs: StubAnswerer())
    return demo_config


def write_eval(tmp_path, method: str, ratio: float, question_ids=(QUESTION, "200_SETB_2"), correct=True):
    folder = tmp_path / "results" / "answers" / "pilot" / "haiku_v2"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{method}_r{ratio:.2f}.jsonl", "w") as f:
        for q in question_ids:
            f.write(json.dumps(saved_record(q, method, ratio, correct)) + "\n")


def start():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def press_run(app, methods=FAST):
    app.multiselect[0].set_value(methods)
    return app.button[0].click().run()


def result_table(app):
    return app.dataframe[0].value


def test_demo_runs_end_to_end(demo_config):
    app = start()
    assert not app.exception
    assert app.selectbox[0].options == ["First example", "Story 200"]  # the label, or the article title
    assert app.selectbox[1].options == ["mock"]  # no API key -> only the mock model is offered
    assert any("Compare the bars." in box.value for box in app.info)
    assert "embedding" in app.multiselect[0].value
    assert "LLMLingua-2" not in app.multiselect[0].options  # slow, and no saved answer to show for it

    app = press_run(app)
    assert not app.exception and not app.error
    table = result_table(app)
    assert list(table["Method"]) == [demo.label(m) for m in FAST]
    assert set(table["Source"]) == {"Live"}
    assert table["Passage tokens"][0].endswith("(100%)") and "(2" in table["Passage tokens"][1]
    assert any("Mock answer model" in w.value for w in app.warning)
    bars = [m.value for m in app.markdown if m.value.startswith("<div style='position:relative")]
    assert len(bars) == 3 and all("left:" in bar for bar in bars)  # one map per method, each with kept text
    assert any(s.label.startswith("Finished in") for s in app.status)


def test_demo_reports_missing_data(demo_config, tmp_path):
    config = yaml.safe_load(demo_config.read_text())
    config["data_dir"] = str(tmp_path / "nowhere")
    demo_config.write_text(yaml.safe_dump(config))
    app = start()
    assert not app.exception
    assert any("Data not found" in e.value for e in app.error)
    assert any("download_data.py" in i.value for i in app.info)


def test_run_needs_a_method(demo_config):
    app = press_run(start(), methods=[])
    assert not app.exception
    assert any("Pick at least one method" in w.value for w in app.warning)


def test_api_model_shows_cost_and_time(with_api_model):
    app = start()
    assert app.selectbox[1].options == ["haiku", "mock"]
    app = press_run(app)
    assert not app.exception and not app.error and not app.warning
    table = result_table(app)
    assert all(cost.startswith("$") for cost in table["Cost per 1,000"])
    assert all(t.endswith(" s") for t in table["Answer time"])
    headline = next(m.value for m in app.markdown if "methods answered correctly" in m.value)
    assert headline.startswith("**3 of 3") and "cheapest correct method" in headline
    assert "$" in headline and "$" not in headline.replace("\\$", "")  # no bare dollar sign: two would form a formula
    backups = list((with_api_model.parent / "results" / "demo_backup").glob("*.json"))
    assert len(backups) == 3  # every live run with a real model is kept as a backup


def test_result_cards_say_right_or_wrong_and_where_the_result_comes_from(with_api_model):
    app = press_run(start())
    cards = next(m.value for m in app.markdown if m.value.startswith("<div class='pcqa-cards'>"))
    assert cards.count("pcqa-card good") == 3 and "pcqa-card bad" not in cards  # the stub is always right
    assert cards.count("✓ Correct") == 3 and cards.count("LIVE · 0.02 s") == 3
    assert demo.short_label("trunc_head") in cards and "per 1,000" in cards


def test_maps_mark_the_answer_sentence_when_the_sample_names_one(demo_config):
    last_sentence = "Sentence 80 of story 100 tells a small fact."  # the article's last sentence (see conftest)
    config = yaml.safe_load(demo_config.read_text())
    samples = Path(config["demo"]["sample_inputs"])
    data = json.loads(samples.read_text())
    data["samples"][0]["answer_quote"] = last_sentence
    samples.write_text(json.dumps(data))

    app = press_run(start(), methods=["full", "trunc_head"])
    assert not app.exception and not app.error
    assert any("class='pcqa-marker'" in m.value for m in app.markdown)  # the pointer above the bars
    bars = [m.value for m in app.markdown if m.value.startswith("<div style='position:relative")]
    assert len(bars) == 2 and all("calc(" in bar for bar in bars)  # the answer line is drawn on every bar
    names = [m.value for m in app.markdown if "answer kept" in m.value or "answer **not kept**" in m.value]
    assert any("answer kept" in n and demo.short_label("full") in n for n in names)
    assert any("not kept" in n and demo.short_label("trunc_head") in n for n in names)  # the end is cut off


def test_no_answer_marker_without_a_marked_sentence(demo_config):
    app = press_run(start())
    assert not any("class='pcqa-marker'" in m.value for m in app.markdown)
    bars = [m.value for m in app.markdown if m.value.startswith("<div style='position:relative")]
    assert bars and not any("calc(" in bar for bar in bars)


def test_one_failing_method_does_not_stop_the_others(demo_config, monkeypatch):
    real = demo.compress_live

    def flaky(compressor, sample, ratio, include_options):
        if compressor.name == "bm25":
            raise RuntimeError("model file is damaged")
        return real(compressor, sample, ratio, include_options)

    monkeypatch.setattr(demo, "compress_live", flaky)
    app = press_run(start())
    assert not app.exception
    table = result_table(app)
    assert list(table["Source"]) == ["Live", "Live", "Failed"]
    assert table["Answer"][2] == "no result"
    assert any("BM25 chunk selection" in e.value and "model file is damaged" in e.value for e in app.error)
    assert any("1 method(s) failed" in s.label for s in app.status)


def test_failed_api_call_shows_the_backup_and_says_so(with_api_model, tmp_path, monkeypatch):
    # An earlier live run of head truncation was saved; now every API call fails.
    config = yaml.safe_load(with_api_model.read_text())
    article = next(a for a in load_quality("train", config["data_dir"]) if a.article_id == "100")
    sample = demo.Sample(article, next(q for q in article.questions if q.question_id == QUESTION), "x", "")
    compressed = demo.compress_live(get_compressor("trunc_head"), sample, 0.25, False)
    answer = demo.answer_live(StubAnswerer(), sample, compressed)
    demo.save_backup(demo.backup_path(tmp_path / "results", QUESTION, "trunc_head", 0.25, "haiku"), compressed, answer)

    class APIConnectionError(Exception):
        pass

    monkeypatch.setattr(demo, "answer_all", lambda answerer, sample, compressed, **kwargs: {m: APIConnectionError() for m in compressed})
    app = press_run(start(), methods=["trunc_head", "bm25"])
    assert not app.exception
    table = result_table(app)
    assert table["Source"][0].startswith("Backup of a live run (20") and table["Answer"][0].endswith("correct")
    assert table["Source"][1] == "Failed"
    assert any("could not run live" in w.value and "Could not reach the Anthropic API" in w.value for w in app.warning)
    assert any("Could not reach the Anthropic API" in e.value for e in app.error)


def test_slow_method_shows_its_saved_evaluation_answer(with_api_model, tmp_path):
    write_eval(tmp_path, "llmlingua2", 0.25)
    write_eval(tmp_path, "trunc_head", 0.25, correct=False)
    app = start()
    assert "LLMLingua-2" in app.multiselect[0].options  # offered because a saved answer exists
    app = press_run(app, methods=["trunc_head", "llmlingua2"])
    assert not app.exception and not app.error
    table = result_table(app)
    assert list(table["Source"]) == ["Live", "Saved (evaluation run)"]
    assert table["Answer time"][1] == "not timed"
    assert table["Evaluation run"][0].endswith("wrong") and table["Evaluation run"][1] == ""
    assert any("the passage was not saved" in c.value for c in app.caption)


def test_whole_dev_set_tab_lists_the_saved_methods(demo_config, tmp_path):
    app = start()
    assert any("No saved evaluation run" in i.value for i in app.info)
    write_eval(tmp_path, "bm25", 0.25)
    write_eval(tmp_path, "trunc_head", 0.25, correct=False)
    write_eval(tmp_path, "bm25", 0.5)
    write_eval(tmp_path, "full", 1.0)
    st.cache_data.clear()
    st.cache_resource.clear()
    app = start()
    table = app.dataframe[0].value
    assert list(table["Method"]) == [demo.label("full"), demo.label("bm25"), demo.label("trunc_head")]
    assert list(table["Accuracy"]) == [100.0, 100.0, 0.0]


def test_map_for_methods_that_remove_words_or_rewrite(demo_config, monkeypatch):
    real = demo.compress_live

    def altered(compressor, sample, ratio, include_options):
        record = real(compressor, sample, ratio, include_options)
        if compressor.name == "trunc_head":  # like LLMLingua-2: words removed inside sentences
            record["compressed_text"] = " ".join(record["compressed_text"].split()[::2])
        if compressor.name == "bm25":  # like a summary: new wording
            record["compressed_text"] = "A retelling in other words of what the narrator recalls and why it mattered."
        return record

    monkeypatch.setattr(demo, "compress_live", altered)
    app = press_run(start())
    assert not app.exception and not app.error
    html = [m.value for m in app.markdown if m.value.startswith("<div style=")]
    assert len(html) == 2
    assert html[0].startswith("<div style='position:relative")  # full article: kept whole
    assert html[1].startswith("<div style='display:flex") and "opacity:0.00" in html[1]  # thinned start, nothing after
    assert any("rewrites the passage in its own words" in c.value for c in app.caption)


def test_sidebar_says_what_a_live_method_still_needs(demo_config, monkeypatch):
    def readiness(method, has_key):
        if method == "bm25":
            return "download", "Will download some/model (about 2.2 GB) the first time it runs."
        if method == "trunc_head":
            return "missing", "Missing package: torch. Run: pip install -r requirements.txt"
        return "ready", "Ready. Needs no model."

    monkeypatch.setattr(demo, "readiness", readiness)
    app = start()
    app.multiselect[0].set_value(FAST).run()
    assert not app.exception
    warnings = [w.value for w in app.warning]
    assert any(w.startswith("BM25 selection: Will download some/model (about 2.2 GB)") for w in warnings)
    assert any(w.startswith("Keep the start cannot run live here. Missing package: torch") for w in warnings)
    assert any("Keep the end: Ready. Needs no model." in m.value for m in app.markdown)  # the setup check lists all


def test_slow_method_shows_its_saved_passage_and_map(with_api_model, tmp_path, quality_dir):
    write_eval(tmp_path, "selective_context", 0.25)
    article = next(a for a in load_quality("train", quality_dir) if any(q.question_id == QUESTION for q in a.questions))
    thinned = " ".join(article.text.split()[::2][:200])  # words removed inside sentences
    folder = tmp_path / "results" / "compressed" / "pilot"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "selective_context_r0.25.jsonl").write_text(json.dumps(
        {"schema_version": 1, "question_id": QUESTION, "method": "selective_context", "target_ratio": 0.25,
         "compressed_text": thinned, "input_tokens": 800, "output_tokens": 200}) + "\n")
    app = press_run(start(), methods=["selective_context"])
    assert not app.exception and not app.error
    assert list(result_table(app)["Source"]) == ["Saved (evaluation run)"]
    html = [m.value for m in app.markdown if m.value.startswith("<div style=")]
    assert len(html) == 1 and html[0].startswith("<div style='display:flex")  # a map from the saved passage
    assert any("Saved passage from the evaluation run" in c.value for c in app.caption)


def test_llm_summary_is_not_offered_on_the_page(with_api_model, tmp_path):
    write_eval(tmp_path, "llm_summary", 0.25)
    write_eval(tmp_path, "bm25", 0.25)
    app = start()
    assert demo.short_label("llm_summary") not in app.multiselect[0].options
    app.toggle[0].set_value(True).run()
    assert demo.short_label("llm_summary") not in app.multiselect[0].options
    table = app.dataframe[0].value
    assert demo.label("llm_summary") not in list(table["Method"]) and demo.label("bm25") in list(table["Method"])
