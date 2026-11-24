"""LLMLingua-2: a token classifier decides which tokens to keep. Question-agnostic.

Owner: neural compressors.

Starting point (check the llmlingua README for the current API before relying on it):

    from llmlingua import PromptCompressor
    self.model = PromptCompressor(model_name=..., use_llmlingua2=True)   # in setup()
    out = self.model.compress_prompt(document, rate=target_tokens / input_tokens)
    return out["compressed_prompt"]

Record the model name and device in `CompressionOutput.meta`.
"""
from __future__ import annotations

from pcqa.compressors import register
from pcqa.compressors._stub import StubCompressor


@register
class LLMLingua2(StubCompressor):
    name = "llmlingua2"
    owner = "neural compressors"
    question_aware = False
