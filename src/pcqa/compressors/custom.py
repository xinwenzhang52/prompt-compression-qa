import re

from pcqa.compressors import register
from pcqa.compressors.llmlingua2 import LLMLingua2
from pcqa.types import CompressionOutput


@register
class Custom(LLMLingua2):
    name = "custom"
    question_aware = True

    embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_tokens = 160

    def setup(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        super().setup()
        self.embedding_tokenizer = AutoTokenizer.from_pretrained(self.embedding_model)
        self.embedder = AutoModel.from_pretrained(self.embedding_model)
        self.embedder.eval()

    def _embed(self, texts: list[str]):
        import torch
        from torch.nn.functional import normalize

        inputs = self.embedding_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = self.embedder(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            return normalize(pooled, dim=1)

    def _chunk_document(self, document: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", document.strip())
        chunks = []
        current = ""

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Split oversized sentences so later words can still be retrieved.
            parts = (
                [sentence]
                if self.tokenizer.count(sentence) <= self.chunk_tokens
                else sentence.split()
            )
            for part in parts:
                candidate = f"{current} {part}" if current else part
                if current and self.tokenizer.count(candidate) > self.chunk_tokens:
                    chunks.append(current)
                    current = part
                else:
                    current = candidate

        if current:
            chunks.append(current)

        return chunks

    def _compress(
        self, document: str, question: str, target_tokens: int
    ) -> CompressionOutput:
        if target_tokens <= 0 or not document.strip():
            return CompressionOutput(text="", meta={})

        original_tokens = self.tokenizer.count(document)
        if original_tokens <= target_tokens:
            return CompressionOutput(text=document, meta={})

        chunks = self._chunk_document(document)
        vectors = self._embed([question, *chunks])
        scores = (vectors[1:] @ vectors[0]).tolist()
        ranked = sorted(range(len(chunks)), key=lambda index: -scores[index])

        top_index = ranked[0]
        top_chunk = chunks[top_index]
        if self.tokenizer.count(top_chunk) > target_tokens:
            top_chunk = self.tokenizer.truncate(top_chunk, target_tokens)

        kept = {top_index: top_chunk}

        # Retrieve up to twice the final context budget before compression.
        pool_budget = min(original_tokens, 2 * target_tokens)
        pool_tokens = self.tokenizer.count(top_chunk)
        candidates = []

        for index in ranked[1:]:
            space = pool_budget - pool_tokens
            if space <= 0:
                break

            chunk = chunks[index]
            size = self.tokenizer.count(chunk)
            if size > space:
                chunk = self.tokenizer.truncate(chunk, space)
                size = self.tokenizer.count(chunk)

            if chunk.strip():
                candidates.append((index, chunk, size))
                pool_tokens += size

        remaining_source_tokens = sum(size for _, _, size in candidates)
        output = top_chunk
        separator_tokens = self.tokenizer.count("\n\n")

        for index, chunk, size in candidates:
            available = target_tokens - self.tokenizer.count(output) - separator_tokens
            if available <= 0:
                break

            # Allocate by chunk length and let unused tokens carry forward.
            budget = min(size, max(1, available * size // remaining_source_tokens))
            remaining_source_tokens -= size

            if size <= budget:
                compressed = chunk
            else:
                compressed = super()._compress(chunk, question, budget).text

            # Restore document order and check the token count after joining.
            while compressed.strip():
                kept[index] = compressed
                candidate = "\n\n".join(kept[i] for i in sorted(kept))
                excess = self.tokenizer.count(candidate) - target_tokens
                if excess <= 0:
                    output = candidate
                    break

                del kept[index]
                length = self.tokenizer.count(compressed)
                if length <= excess:
                    break
                trimmed = self.tokenizer.truncate(compressed, length - excess)
                if trimmed == compressed:
                    break
                compressed = trimmed

        return CompressionOutput(
            text=output,
            meta={
                "embedding_model": self.embedding_model,
                "retrieved_chunks": 1 + len(candidates),
                "retained_chunks": len(kept),
            },
        )