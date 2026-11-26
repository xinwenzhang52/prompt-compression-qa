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
from pcqa.compressors.base import Compressor
from pcqa.compressors.retrieval import sentence_chunks
from pcqa.types import CompressionOutput


@register
class LongLLMLingua(Compressor):
    name = "longllmlingua"
    question_aware = True
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    chunk_tokens = 256

    def setup(self) -> None:
        import torch
        from llmlingua import PromptCompressor

        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = PromptCompressor(
            model_name=self.model_name,
            device_map=self.device,
            model_config={\
                "trust_remote_code": False,
                "torch_dtype": torch.float32,
            },
        )

    def _compress(
        self, document: str, question: str, target_tokens: int
    ) -> CompressionOutput:
        input_tokens = self.tokenizer.count(document)
        meta = {
            "model_name": self.model_name,
            "device": self.device,
            "chunk_tokens": self.chunk_tokens,
        }

        if input_tokens <= target_tokens:
            return CompressionOutput(text=document, meta=meta)

        if not question.strip():
            raise ValueError("LongLLMLingua requires a question")

        chunks = []
        for start, end in sentence_chunks(document, self.tokenizer, self.chunk_tokens):
            for piece in self.tokenizer.split(document[start:end], self.chunk_tokens):
                if piece.strip():
                    chunks.append(piece.strip())

        # Convert the shared token budget to TinyLlama's token scale.
        model_tokens = self.model.get_token_length(
            "\n\n".join(chunks), add_special_tokens=False
        )
        model_budget = max(1, round(model_tokens * target_tokens / input_tokens))

        result = self.model.compress_prompt(
            chunks,
            question=question,
            target_token=model_budget,
            rank_method="longllmlingua",
            condition_in_question="after_condition",
            reorder_context="sort",
            dynamic_context_compression_ratio=0.3,
            condition_compare=True,
            concate_question=False,
        )

        text = self.tokenizer.truncate(result["compressed_prompt"], target_tokens)
        return CompressionOutput(text=text, meta=meta)