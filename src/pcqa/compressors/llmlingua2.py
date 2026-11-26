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
from pcqa.compressors.base import Compressor
from pcqa.types import CompressionOutput


@register
class LLMLingua2(Compressor):
    name = "llmlingua2"
    question_aware = False
    model_name = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"

    def setup(self) -> None:
        import torch
        from llmlingua import PromptCompressor

        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = PromptCompressor(
            model_name=self.model_name,
            device_map=self.device,
            use_llmlingua2=True,
        )

    def _compress(
        self, document: str, question: str, target_tokens: int
    ) -> CompressionOutput:
        if self.tokenizer.count(document) <= target_tokens:
            text = document
        else:
            result = self.model.compress_prompt(
                document,
                target_token=target_tokens,
                use_context_level_filter=False,
            )
            text = self.tokenizer.truncate(
                result["compressed_prompt"], target_tokens
            )

        return CompressionOutput(
            text=text,
            meta={"model_name": self.model_name, "device": self.device},
        )
