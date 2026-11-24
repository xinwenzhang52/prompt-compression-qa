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
    assert "compressed passage" in request["messages"][0]["content"]
    assert out.predicted == "B" and out.raw_response == "Answer: B"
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
