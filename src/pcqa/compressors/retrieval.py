"""Retrieval-based compression: split the article into chunks, score each chunk
against the question, keep the best chunks up to the token budget, and return them
in their original order.

Owner: retrieval + demo.

To implement a method: replace `StubCompressor` with `Compressor`, delete `owner`,
and write `_compress`. Suggested shared pieces for this file:

    split_fixed(document, chunk_tokens)        -> list[str]   # fixed-length chunks
    split_sentences(document, max_tokens)      -> list[str]   # sentence/paragraph aligned
    select(chunks, scores, target_tokens)      -> str         # greedy fill, original order

The fixed-vs-sentence chunking ablation needs both splitters for the same scorer,
so each scorer is registered twice (`*_fixed` uses fixed-length chunks).
Put heavy imports (rank_bm25, sentence_transformers) and model loading in `setup()`.
"""
from __future__ import annotations

from pcqa.compressors import register
from pcqa.compressors._stub import StubCompressor


class _Retrieval(StubCompressor):
    owner = "retrieval + demo"
    question_aware = True


@register
class BM25(_Retrieval):
    """BM25 chunk selection, sentence/paragraph-aligned chunks."""

    name = "bm25"


@register
class BM25Fixed(_Retrieval):
    """BM25 chunk selection, fixed-length chunks (ablation)."""

    name = "bm25_fixed"


@register
class Embedding(_Retrieval):
    """Embedding-similarity chunk selection, sentence/paragraph-aligned chunks."""

    name = "embedding"


@register
class EmbeddingFixed(_Retrieval):
    """Embedding-similarity chunk selection, fixed-length chunks (ablation)."""

    name = "embedding_fixed"
