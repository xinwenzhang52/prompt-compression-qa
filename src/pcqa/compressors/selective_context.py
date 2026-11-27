"""Token-level Selective Context using GPT-2 self-information.

See Li et al. (2023), https://aclanthology.org/2023.emnlp-main.391/.
"""
from __future__ import annotations

from pcqa.compressors import register
from pcqa.compressors.base import Compressor
from pcqa.tokens import Tokenizer
from pcqa.types import CompressionOutput


@register
class SelectiveContext(Compressor):
    name = "selective_context"
    question_aware = False

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        model_name: str = "openai-community/gpt2",
        device: str = "cpu",
    ):
        super().__init__(tokenizer)
        self.model_name = model_name
        self.device = device

    def setup(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._model_tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, use_safetensors=True).eval()
        self._model.to(self.device)
        self._context_tokens = self._model.config.max_position_embeddings
        self._stride = max(1, self._context_tokens // 2)

    def _score_tokens(self, token_ids: list[int]) -> list[float]:
        """Score each article token once, with overlapping windows of preceding text."""
        torch = self._torch
        ids = torch.tensor([self._model_tokenizer.bos_token_id, *token_ids], device=self.device)
        scores = []
        with torch.inference_mode():
            for start in range(0, len(token_ids), self._stride):
                end = min(start + self._stride, len(token_ids))
                window_start = max(0, end - self._context_tokens)
                # Each output position predicts the following token. The prefix
                # supplies context, and only the new tokens contribute scores.
                logits = self._model(ids[None, window_start:end], use_cache=False).logits
                scores.extend(torch.nn.functional.cross_entropy(
                    logits[0, -(end - start):], ids[start + 1:end + 1], reduction="none",
                ).tolist())
        return scores

    def _compress(self, document: str, question: str, target_tokens: int) -> CompressionOutput:
        meta = {"model": self.model_name, "unit": "token", "device": self.device, "stride": self._stride}
        if self.tokenizer.count(document) <= target_tokens:
            return CompressionOutput(text=document, meta=meta)

        encoded = self._model_tokenizer(
            document, add_special_tokens=False, return_offsets_mapping=True, verbose=False,
        )
        scores = self._score_tokens(encoded["input_ids"])
        spans: list[tuple[int, int, float]] = []
        for (start, end), score in zip(encoded["offset_mapping"], scores, strict=True):
            if start == end or document[start:end].isspace():
                continue
            # Several byte tokens can map to one Unicode character. Keep or
            # remove them together so a cut cannot damage the original text.
            if spans and start < spans[-1][1]:
                previous_start, previous_end, previous_score = spans[-1]
                spans[-1] = (previous_start, max(previous_end, end), max(previous_score, score))
            else:
                spans.append((start, end, score))

        return CompressionOutput(text=self._fit_budget(document, spans, target_tokens), meta=meta)

    def _fit_budget(self, document: str, spans: list[tuple[int, int, float]], budget: int) -> str:
        ranked = sorted(range(len(spans)), key=lambda i: -spans[i][2])

        def render(indices: list[int]) -> str:
            groups: list[tuple[int, int]] = []
            previous = -2
            for i in sorted(indices):
                start, end, _ = spans[i]
                if i == previous + 1:
                    groups[-1] = (groups[-1][0], end)
                else:
                    groups.append((start, end))
                previous = i
            return " ".join(document[start:end].strip() for start, end in groups)

        # GPT-2 chooses what to retain. The shared tokenizer measures the joined
        # text, since its token boundaries and counts can differ from GPT-2's.
        best = ""
        best_count = 0
        low, high = 1, len(ranked)
        while low <= high:
            size = (low + high) // 2
            candidate = render(ranked[:size])
            count = self.tokenizer.count(candidate)
            if count == budget:
                return candidate
            if count < budget:
                if count > best_count:
                    best, best_count = candidate, count
                low = size + 1
            else:
                high = size - 1

        if not best:
            # With a tiny budget, the highest-scoring token can be too large
            # under the shared tokenizer even if a lower-scoring one fits.
            for i in ranked:
                candidate = render([i])
                if 0 < self.tokenizer.count(candidate) <= budget:
                    return candidate
        return best
