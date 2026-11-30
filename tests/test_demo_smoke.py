"""Demo smoke test: the page loads, a run completes, and the results are shown."""
import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "demo" / "app.py"


@pytest.fixture
def demo_config(tmp_path, quality_dir, monkeypatch):
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps({"question_set": "pilot", "question_ids": ["100_SETA_1", "200_SETB_2"]}))
    config = {
        "data_dir": str(quality_dir),
        "results_dir": str(tmp_path / "results"),
        "tokenizer": "regex",
        "retention_ratios": [0.25, 0.5, 0.75],
        "query_includes_options": False,
        "question_sets": {"pilot": {"split": "train", "question_ids": None}},
        "answer": {"max_tokens": 16, "temperature": None, "models": {"haiku": {"id": "x"}}},
        "demo": {"sample_inputs": str(samples)},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("PCQA_CONFIG", str(path))
    # Keep the smoke test independent of a developer's ignored project .env file.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    return path


def test_demo_runs_end_to_end(demo_config):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert app.selectbox[2].options == ["mock"]  # no API key -> only the mock model is offered

    app.selectbox[1].select("trunc_head")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.metric) == 4
    assert "of" in app.metric[0].value
    assert any("Mock answer model" in w.value for w in app.warning)


def test_demo_reports_missing_data(demo_config, tmp_path):
    config = yaml.safe_load(demo_config.read_text())
    config["data_dir"] = str(tmp_path / "nowhere")
    demo_config.write_text(yaml.safe_dump(config))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert any("Data not found" in e.value for e in app.error)
