import pytest

from pcqa.compressors import available, get_compressor, implemented
from pcqa.types import CompressionResult

PLANNED = {
    "full", "no_passage", "trunc_head", "trunc_tail", "trunc_headtail",
    "bm25", "bm25_fixed", "embedding", "embedding_fixed",
    "llmlingua2", "longllmlingua", "selective_context", "hybrid",
}
RATIOS = (0.25, 0.5, 0.75)
# The LLMLingua methods (including `custom`, which is built on LLMLingua-2) need real model
# weights and are exercised in pilot runs.
OFFLINE_METHODS = [
    name for name in implemented() if name not in {"llmlingua2", "longllmlingua", "llm_summary", "custom"}
]


def test_registry_lists_all_planned_methods():
    assert PLANNED <= set(available())
    assert {"full", "trunc_head", "trunc_tail", "trunc_headtail"} <= set(implemented())


def test_unknown_method_is_an_error():
    with pytest.raises(KeyError):
        get_compressor("does_not_exist")


@pytest.mark.parametrize("name", sorted(set(available()) - set(implemented())))
def test_stubs_say_they_are_not_implemented(name, articles):
    with pytest.raises(NotImplementedError, match=name):
        get_compressor(name).compress(articles[0].text, "a question", 0.5)


# The contract runs for implemented methods that can run offline in this suite.
def test_no_passage_gives_the_model_nothing(articles):
    result = get_compressor("no_passage").compress(articles[0].text, "a question", 0.0)
    assert result.text == "" and result.output_tokens == 0 and result.actual_ratio == 0.0
    assert result.input_tokens > 0


@pytest.mark.parametrize("name", [n for n in OFFLINE_METHODS if n != "no_passage"])
@pytest.mark.parametrize("ratio", RATIOS)
def test_contract(name, ratio, articles, make_compressor):
    compressor = make_compressor(name)
    document = articles[0].text
    result = compressor.compress(document, "What happens in part 1?", ratio)

    assert isinstance(result, CompressionResult)
    assert result.text.strip()
    assert result.input_tokens == compressor.tokenizer.count(document)
    assert result.output_tokens == compressor.tokenizer.count(result.text)
    assert result.target_tokens == round(result.input_tokens * ratio)
    assert result.compress_time_s >= 0
    assert result.aux_cost_usd >= 0
    assert compressor.setup_time_s is not None
    if name == "full":
        assert result.text == document
    else:
        # Aim for the budget. Small overshoot is tolerated; adjust if a method needs more.
        assert result.output_tokens <= result.target_tokens * 1.10 + 5
        assert result.output_tokens < result.input_tokens


@pytest.mark.parametrize("name", OFFLINE_METHODS)
def test_question_agnostic_methods_ignore_the_question(name, articles, make_compressor):
    compressor = make_compressor(name)
    if compressor.question_aware:
        pytest.skip("question-aware method")
    a = compressor.compress(articles[0].text, "first question", 0.5).text
    b = compressor.compress(articles[0].text, "a very different question", 0.5).text
    assert a == b


@pytest.mark.parametrize("ratio", [0, -0.1, 1.5])
def test_invalid_ratio_is_rejected(ratio, articles):
    with pytest.raises(ValueError):
        get_compressor("trunc_head").compress(articles[0].text, "q", ratio)


def test_head_tail_keeps_both_ends(articles):
    document = articles[0].text
    text = get_compressor("trunc_headtail").compress(document, "q", 0.25).text
    assert text.startswith(document[:40])
    assert text.endswith(document[-40:])
    assert "[...]" in text
