"""Question-aware chunk retrieval followed by LLMLingua-2 token pruning."""
from __future__ import annotations

from math import isfinite

from pcqa.compressors import get_compressor, register
from pcqa.compressors.base import Compressor
from pcqa.tokens import Tokenizer
from pcqa.types import CompressionOutput


@register
class Hybrid(Compressor):
    name = "hybrid"
    question_aware = True

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        retrieval_method: str = "bm25",
        coarse_multiplier: float = 2.0,
    ):
        super().__init__(tokenizer)
        if retrieval_method not in ("bm25", "embedding"):
            raise ValueError("retrieval_method must be 'bm25' or 'embedding'")
        if not isfinite(coarse_multiplier) or coarse_multiplier <= 1:
            raise ValueError("coarse_multiplier must be finite and greater than 1")
        self.retrieval_method = retrieval_method
        self.coarse_multiplier = coarse_multiplier

    def setup(self) -> None:
        self._retriever = get_compressor(self.retrieval_method, tokenizer=self.tokenizer)
        self._pruner = get_compressor("llmlingua2", tokenizer=self.tokenizer)
        self._retriever.ensure_setup()
        self._pruner.ensure_setup()

    def _compress(self, document: str, question: str, target_tokens: int) -> CompressionOutput:
        input_tokens = self.tokenizer.count(document)
        retrieval_budget = input_tokens
        retrieved = CompressionOutput(text=document)
        if input_tokens > target_tokens:
            # Save at least half the available reduction for retrieval at higher
            # retention levels, where doubling the target could keep the full text.
            midpoint = target_tokens + (input_tokens - target_tokens) // 2
            retrieval_budget = round(min(target_tokens * self.coarse_multiplier, midpoint))
            retrieved = self._retriever._compress(document, question, retrieval_budget)
            if isinstance(retrieved, str):
                retrieved = CompressionOutput(text=retrieved)

        pruned = self._pruner._compress(retrieved.text, "", target_tokens)
        if isinstance(pruned, str):
            pruned = CompressionOutput(text=pruned)
        return CompressionOutput(
            text=pruned.text,
            aux_cost_usd=retrieved.aux_cost_usd + pruned.aux_cost_usd,
            meta={
                "retrieval_method": self.retrieval_method,
                "retrieval_target_tokens": retrieval_budget,
                "retrieval_output_tokens": self.tokenizer.count(retrieved.text),
                "pruning_target_tokens": target_tokens,
                "retrieval": retrieved.meta,
                "llmlingua2": pruned.meta,
            },
        )
