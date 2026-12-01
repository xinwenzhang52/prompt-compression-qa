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


class _LegacyCacheModel:
    """Lets llmlingua 0.2.2 work with transformers 5.

    llmlingua reads and trims the model's key-value cache as a list of [key, value] pairs,
    one per layer. transformers 5 returns a Cache object instead and no longer accepts the
    list, so LongLLMLingua failed on any article longer than one step ("too many values to
    unpack"). This wrapper converts the cache in both directions and passes everything else
    through. With an older transformers, whose cache has no `layers`, it changes nothing.
    """

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, *args, past_key_values=None, **kwargs):
        if past_key_values is not None and not hasattr(past_key_values, "layers"):
            from transformers import DynamicCache

            if hasattr(DynamicCache, "from_legacy_cache"):  # transformers 4 takes the list as it is
                pass
            else:
                past_key_values = DynamicCache(ddp_cache_data=[(k, v) for k, v in past_key_values])
        response = self._model(*args, past_key_values=past_key_values, **kwargs)
        cache = getattr(response, "past_key_values", None)
        if cache is not None and hasattr(cache, "layers"):
            response.past_key_values = [[layer.keys, layer.values] for layer in cache.layers]
        return response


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
        self.model.model = _LegacyCacheModel(self.model.model)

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