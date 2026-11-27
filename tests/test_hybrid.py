import pytest

from pcqa.compressors import get_compressor
from pcqa.compressors.llmlingua2 import LLMLingua2
from pcqa.compressors.retrieval import BM25, Embedding
from pcqa.types import CompressionOutput


@pytest.mark.parametrize(
    ("retriever", "ratio", "retrieval_budget", "final_budget"),
    [(BM25, 0.25, 10, 5), (Embedding, 0.75, 17, 15)],
)
def test_hybrid_passes_the_query_only_to_retrieval(
    retriever, ratio, retrieval_budget, final_budget, tokenizer, monkeypatch,
):
    document = " ".join(f"word{i}" for i in range(20))
    question = "What evidence matters?"
    calls = []

    def retrieve(self, text, query, budget):
        calls.append((text, query, budget))
        return CompressionOutput(
            tokenizer.truncate(text, budget, side="tail"), aux_cost_usd=0.001,
        )

    def prune(self, text, query, budget):
        calls.append((text, query, budget))
        return CompressionOutput(tokenizer.truncate(text, budget), aux_cost_usd=0.002)

    monkeypatch.setattr(retriever, "setup", lambda self: None)
    monkeypatch.setattr(retriever, "_compress", retrieve)
    monkeypatch.setattr(LLMLingua2, "setup", lambda self: None)
    monkeypatch.setattr(LLMLingua2, "_compress", prune)

    compressor = get_compressor("hybrid", tokenizer=tokenizer, retrieval_method=retriever.name)
    result = compressor.compress(document, question, ratio)

    selected = tokenizer.truncate(document, retrieval_budget, side="tail")
    assert calls == [(document, question, retrieval_budget), (selected, "", final_budget)]
    assert result.text == tokenizer.truncate(selected, final_budget)
    assert result.output_tokens == result.target_tokens == final_budget
    assert result.meta["retrieval_target_tokens"] == retrieval_budget
    assert result.meta["retrieval_output_tokens"] == retrieval_budget
    assert result.meta["pruning_target_tokens"] == final_budget
    assert result.aux_cost_usd == pytest.approx(0.003)
