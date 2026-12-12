"""Integration: compress -> answer -> validate -> summarize, with no API call."""
from types import SimpleNamespace

from pcqa.answer import AnthropicAnswerer, MockAnswerer
from pcqa.compressors import get_compressor
from pcqa.io import validate_answer, validate_compressed
from pcqa.pipeline import answer_question, compress_question
from pcqa.stats import summarize


class FakeClient:
    """Stands in for anthropic.Anthropic(); replies with a fixed text."""

    def __init__(self, reply="B"):
        self.reply = reply
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking="..."), SimpleNamespace(type="text", text=self.reply)],
            usage=SimpleNamespace(input_tokens=2000, output_tokens=4),
        )


def test_end_to_end_with_mock_answerer(articles):
    compressor, answerer = get_compressor("trunc_headtail"), MockAnswerer()
    answers = []
    for article in articles:
        for question in article.questions:
            compressed = validate_compressed(compress_question(compressor, article, question, 0.5))
            answers.append(validate_answer(answer_question(answerer, question, compressed)))
    assert len(answers) == 15
    assert {a["model"] for a in answers} == {"mock"}
    assert {a["prompt_version"] for a in answers} == {"v2"} and not any(a["unsure"] for a in answers)
    assert all(a["correct"] == (a["predicted"] == a["gold"]) for a in answers)
    rows = summarize(answers, n_resamples=100)
    assert rows[0]["n_questions"] == 15 and rows[0]["mean_total_cost_usd"] is None


def test_anthropic_answerer_request_and_cost(articles):
    question = articles[0].questions[0]  # 100_SETA_1, gold "B"
    client = FakeClient(reply="Answer: B")
    answerer = AnthropicAnswerer("some-model", client=client, input_usd_per_mtok=1.0, output_usd_per_mtok=5.0)
    out = answerer.answer("compressed passage", question)

    request = client.requests[0]
    assert request["model"] == "some-model" and request["max_tokens"] == 16
    assert "temperature" not in request  # not sent unless configured
    assert "thinking" not in request and "output_config" not in request
    assert "compressed passage" in request["messages"][0]["content"]
    assert out.predicted == "B" and out.raw_response == "Answer: B" and out.unsure is False
    assert "question mark" in request["system"]  # the default prompt is the forced-choice one
    assert (out.api_input_tokens, out.api_output_tokens) == (2000, 4)
    assert abs(out.cost_usd - (2000 * 1.0 + 4 * 5.0) / 1e6) < 1e-12


def test_anthropic_answerer_without_prices_reports_no_cost(articles):
    answerer = AnthropicAnswerer("some-model", client=FakeClient(reply="I am not sure"), temperature=0.0)
    out = answerer.answer("passage", articles[0].questions[0])
    assert out.predicted is None and out.cost_usd is None
    assert answerer.client.requests[0]["temperature"] == 0.0


def test_mismatched_record_is_rejected(articles):
    article = articles[0]
    compressed = compress_question(get_compressor("full"), article, article.questions[0], 1.0)
    try:
        answer_question(MockAnswerer(), article.questions[1], compressed)
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


def test_anthropic_answerer_sends_thinking_and_effort_when_configured(articles):
    client = FakeClient(reply="C")
    answerer = AnthropicAnswerer("some-model", client=client, thinking="disabled", effort="low", max_tokens=16)
    answerer.answer("passage", articles[0].questions[0])
    request = client.requests[0]
    assert request["thinking"] == {"type": "disabled"}
    assert request["output_config"] == {"effort": "low"}


def test_anthropic_answerer_rejects_unknown_thinking_setting():
    try:
        AnthropicAnswerer("some-model", client=FakeClient(), thinking="off")
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


def test_a_reply_cut_off_before_any_text_is_recorded_as_no_answer(articles):
    """What Haiku 5.5 returns when thinking uses up max_tokens: a thinking block, no text."""
    from types import SimpleNamespace

    client = FakeClient()
    client.messages = SimpleNamespace(
        create=lambda **request: SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking="...")],
            usage=SimpleNamespace(input_tokens=1500, output_tokens=16),
        )
    )
    out = AnthropicAnswerer("some-model", client=client).answer("passage", articles[0].questions[0])
    assert out.predicted is None and out.raw_response == ""


def test_config_settings_reach_the_answerer(monkeypatch):
    import anthropic

    from pcqa.answer import make_answerer
    from pcqa.config import load_config

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: FakeClient())
    config = load_config()
    answerer = make_answerer("haiku", config)
    assert answerer.model_id == "claude-haiku-5-5"
    assert answerer.thinking == config["answer"]["thinking"]
    assert answerer.max_tokens == config["answer"]["max_tokens"]
    assert answerer.input_usd_per_mtok == 0.10 and answerer.output_usd_per_mtok == 0.50
    assert answerer.prompt_version == config["answer"]["prompt_version"] == "v2"


def test_a_model_can_override_the_shared_thinking_setting(monkeypatch):
    import anthropic

    from pcqa.answer import make_answerer
    from pcqa.config import load_config

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: FakeClient())
    config = load_config()
    sonnet = make_answerer("sonnet", config)
    assert sonnet.model_id == "claude-sonnet-5-5"
    assert config["answer"]["thinking"] == "disabled" and sonnet.thinking == "between_tools"
    assert sonnet.max_tokens == config["answer"]["max_tokens"]  # everything else is shared
    assert sonnet.input_usd_per_mtok == 2.00 and sonnet.output_usd_per_mtok == 10.00
    assert make_answerer("haiku", config).thinking == "disabled"


def test_unsure_answers_and_prompt_version_are_recorded(articles):
    article = articles[0]
    question = article.questions[0]  # gold "B"
    compressed = compress_question(get_compressor("trunc_head"), article, question, 0.5)

    v2 = AnthropicAnswerer("some-model", client=FakeClient(reply="B?"))
    record = validate_answer(answer_question(v2, question, compressed))
    assert record["predicted"] == "B" and record["correct"] and record["unsure"] and record["prompt_version"] == "v2"

    v1_client = FakeClient(reply="B")
    v1 = AnthropicAnswerer("some-model", client=v1_client, prompt_version="v1")
    record = answer_question(v1, question, compressed)
    assert record["prompt_version"] == "v1" and "question mark" not in v1_client.requests[0]["system"]
