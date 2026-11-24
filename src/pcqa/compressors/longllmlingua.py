"""LongLLMLingua: question-aware, coarse-to-fine compression using a small causal LM.

Owner: neural compressors.

Starting point (check the llmlingua README for the current API before relying on it):

    from llmlingua import PromptCompressor
    self.model = PromptCompressor(model_name=<small causal LM>)          # in setup()
    out = self.model.compress_prompt(
        paragraphs, question=question, target_token=target_tokens,
        rank_method="longllmlingua", condition_in_question="after_condition",
        reorder_context="sort", dynamic_context_compression_ratio=0.3,
        condition_compare=True,
    )
    return out["compressed_prompt"]

This is the slowest method. Record the LM name and device in `CompressionOutput.meta`.
"""
from __future__ import annotations

from pcqa.compressors import register
from pcqa.compressors._stub import StubCompressor


@register
class LongLLMLingua(StubCompressor):
    name = "longllmlingua"
    owner = "neural compressors"
    question_aware = True
