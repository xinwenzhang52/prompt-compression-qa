"""Retrieval-based compression (method 2).

Split the article into chunks, score each chunk against the question, keep the
best-scoring chunks that fit the token budget, and return them in their original order.

Two scorers:

* BM25: word overlap, weighted by how rare each word is among the article's chunks.
* Embedding: cosine similarity between sentence embeddings of the question and the chunk.

Two ways to chunk, which is the chunking ablation:

* sentence/paragraph-aligned (`bm25`, `embedding`): a chunk is a run of whole
  paragraphs, or whole sentences when one paragraph is too long. Chunks vary in length
  and never cut a sentence.
* fixed-length (`bm25_fixed`, `embedding_fixed`): every chunk has the same number of
  tokens, so a cut can fall in the middle of a sentence.

Both use the same `chunk_tokens` limit, so the only difference is where the cuts fall.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Sequence

import numpy as np

from pcqa.compressors import register
from pcqa.compressors.base import Compressor
from pcqa.tokens import Tokenizer
from pcqa.types import CompressionOutput

Span = tuple[int, int]  # [start, end) character positions in the article

DEFAULT_CHUNK_TOKENS = 128
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GAP = "\n\n"  # put between kept pieces that were not next to each other
_GAP_SLACK = 2  # tokens reserved per chunk for the separator


# --------------------------------------------------------------------------- chunking

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"[.!?]+[\"'”’)\]]*\s+")
_LAST_WORD = re.compile(r"([A-Za-z]+)\W*$")
# A period after one of these, or after a single letter (an initial), does not end a sentence.
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "col", "gen", "lt", "sgt", "capt"}


def paragraph_spans(text: str) -> list[Span]:
    """Spans of the paragraphs (text between blank lines), without surrounding whitespace."""
    spans, start = [], 0
    for match in list(_PARAGRAPH_BREAK.finditer(text)) + [None]:
        end = match.start() if match else len(text)
        span = _strip(text, start, end)
        if span:
            spans.append(span)
        start = match.end() if match else end
    return spans


def sentence_spans(text: str, start: int, end: int) -> list[Span]:
    """Spans of the sentences inside text[start:end]. Rule-based; good enough for chunking."""
    spans, cursor = [], start
    for match in _SENTENCE_END.finditer(text, start, end):
        cut = match.end()
        if cut < end and text[cut].islower():
            continue  # "... etc. and so on": the next word is not capitalized
        if match.group().startswith("."):
            word = _LAST_WORD.search(text[cursor : match.start()])
            if word and (len(word.group(1)) == 1 or word.group(1).lower() in _ABBREVIATIONS):
                continue  # "Mr. Smith", "J. R. Smith"
        span = _strip(text, cursor, cut)
        if span:
            spans.append(span)
        cursor = cut
    tail = _strip(text, cursor, end)
    if tail:
        spans.append(tail)
    return spans


def _strip(text: str, start: int, end: int) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def sentence_chunks(text: str, tokenizer: Tokenizer, chunk_tokens: int) -> list[Span]:
    """Sentence/paragraph-aligned chunks of at most about `chunk_tokens` tokens.

    Whole paragraphs are packed together while they fit. A paragraph longer than the
    limit is packed sentence by sentence. A single sentence longer than the limit
    becomes its own chunk; it is never cut.
    """
    units: list[Span] = []
    for start, end in paragraph_spans(text):
        if tokenizer.count(text[start:end]) <= chunk_tokens:
            units.append((start, end))
        else:
            units.extend(sentence_spans(text, start, end))

    chunks: list[Span] = []
    current: Span | None = None
    current_tokens = 0
    for start, end in units:
        size = tokenizer.count(text[start:end])
        if current is not None and current_tokens + size > chunk_tokens:
            chunks.append(current)
            current, current_tokens = None, 0
        current = (current[0] if current else start, end)
        current_tokens += size
    if current is not None:
        chunks.append(current)
    return chunks


def fixed_chunks(text: str, tokenizer: Tokenizer, chunk_tokens: int) -> list[Span]:
    """Fixed-length chunks of `chunk_tokens` tokens. Cuts ignore sentence boundaries."""
    spans, start = [], 0
    for piece in tokenizer.split(text, chunk_tokens):
        span = _strip(text, start, start + len(piece))
        if span:
            spans.append(span)
        start += len(piece)
    return spans


# -------------------------------------------------------------------------- selection


def select_chunks(
    text: str, chunks: Sequence[Span], scores: Sequence[float], target_tokens: int, tokenizer: Tokenizer
) -> tuple[str, list[int]]:
    """Keep the best-scoring chunks that fit `target_tokens`; return them in article order.

    Chunks are tried from the highest score down. One that does not fit is skipped, and
    smaller ones after it can still be added. Ties go to the earlier chunk, so when the
    question matches little, the rest of the budget is filled from the start of the article.
    """
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    chosen: list[int] = []
    remaining = target_tokens
    for i in order:
        cost = tokenizer.count(text[chunks[i][0] : chunks[i][1]]) + _GAP_SLACK
        if cost <= remaining:
            chosen.append(i)
            remaining -= cost

    kept_text = _assemble(text, chunks, chosen)
    while chosen and tokenizer.count(kept_text) > target_tokens:
        chosen.pop()  # the lowest-scoring chunk that was added
        kept_text = _assemble(text, chunks, chosen)

    if not chosen and order:
        # The budget is smaller than any chunk: keep the start of the best chunk.
        best = order[0]
        kept_text = tokenizer.truncate(text[chunks[best][0] : chunks[best][1]], target_tokens, side="head")
    return kept_text, sorted(chosen)


def _assemble(text: str, chunks: Sequence[Span], chosen: Sequence[int]) -> str:
    """Join the chosen chunks in order. Neighbors keep the original text between them."""
    pieces: list[str] = []
    run_start = run_end = None
    previous = None
    for i in sorted(chosen):
        if previous is not None and i == previous + 1:
            run_end = chunks[i][1]
        else:
            if run_start is not None:
                pieces.append(text[run_start:run_end])
            run_start, run_end = chunks[i]
        previous = i
    if run_start is not None:
        pieces.append(text[run_start:run_end])
    return GAP.join(pieces)


# ---------------------------------------------------------------------------- scoring

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def bm25_scores(query: str, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Okapi BM25 score of each document for the query.

    Word statistics come from `documents` only (here: the chunks of one article), so a
    word that appears in most chunks counts for little. That is why no stop-word list
    is needed.
    """
    tokenized = [words(d) for d in documents]
    n = len(tokenized)
    if n == 0:
        return []
    average_length = sum(len(t) for t in tokenized) / n or 1.0
    document_frequency = Counter(term for tokens in tokenized for term in set(tokens))
    query_terms = set(words(query))
    scores = []
    for tokens in tokenized:
        frequency = Counter(tokens)
        length_norm = k1 * (1 - b + b * len(tokens) / average_length)
        score = 0.0
        for term in query_terms:
            tf = frequency.get(term, 0)
            if tf:
                df = document_frequency[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + length_norm)
        scores.append(score)
    return scores


def cosine_scores(query_vector: np.ndarray, chunk_vectors: np.ndarray) -> list[float]:
    """Cosine similarity of each chunk vector to the query vector."""
    q = np.asarray(query_vector, dtype=float)
    c = np.asarray(chunk_vectors, dtype=float)
    q = q / (np.linalg.norm(q) or 1.0)
    norms = np.linalg.norm(c, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return ((c / norms) @ q).tolist()


# ------------------------------------------------------------------------ compressors


class _Retrieval(Compressor):
    question_aware = True
    chunking = "sentence"  # or "fixed"
    scorer = ""

    def __init__(self, tokenizer: Tokenizer | None = None, chunk_tokens: int = DEFAULT_CHUNK_TOKENS):
        super().__init__(tokenizer)
        if chunk_tokens < 1:
            raise ValueError(f"chunk_tokens must be at least 1, got {chunk_tokens}")
        self.chunk_tokens = chunk_tokens

    def _chunks(self, document: str) -> list[Span]:
        make = fixed_chunks if self.chunking == "fixed" else sentence_chunks
        return make(document, self.tokenizer, self.chunk_tokens)

    def _score(self, question: str, chunk_texts: list[str]) -> list[float]:
        raise NotImplementedError

    def _meta(self) -> dict:
        return {}

    def _compress(self, document: str, question: str, target_tokens: int) -> CompressionOutput:
        chunks = self._chunks(document)
        if not chunks:
            return CompressionOutput(text=document)
        scores = self._score(question, [document[start:end] for start, end in chunks])
        text, chosen = select_chunks(document, chunks, scores, target_tokens, self.tokenizer)
        meta = {
            "scorer": self.scorer,
            "chunking": self.chunking,
            "chunk_tokens": self.chunk_tokens,
            "n_chunks": len(chunks),
            "n_selected": len(chosen),
            "selected": chosen,
            **self._meta(),
        }
        return CompressionOutput(text=text, meta=meta)


class _BM25(_Retrieval):
    scorer = "bm25"

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        super().__init__(tokenizer, chunk_tokens)
        self.k1, self.b = k1, b

    def _score(self, question: str, chunk_texts: list[str]) -> list[float]:
        return bm25_scores(question, chunk_texts, k1=self.k1, b=self.b)

    def _meta(self) -> dict:
        return {"k1": self.k1, "b": self.b}


class _Embedding(_Retrieval):
    scorer = "embedding"

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        encoder: Callable[[list[str]], np.ndarray] | None = None,
    ):
        """`encoder` maps a list of texts to one vector per text. Leave it unset to load
        `model_name` with sentence-transformers; tests pass a small fake instead."""
        super().__init__(tokenizer, chunk_tokens)
        self.model_name = model_name
        self.device = device
        self._encoder = encoder
        self._custom_encoder = encoder is not None

    def setup(self) -> None:
        if self._encoder is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                f"{self.name} needs the sentence-transformers package: pip install sentence-transformers"
            ) from error
        model = SentenceTransformer(self.model_name, device=self.device)
        self.device = str(model.device)
        self._encoder = lambda texts: model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def _score(self, question: str, chunk_texts: list[str]) -> list[float]:
        # Collapse the hard line breaks of the source text before embedding.
        texts = [" ".join(t.split()) for t in [question] + chunk_texts]
        vectors = np.asarray(self._encoder(texts))
        return cosine_scores(vectors[0], vectors[1:])

    def _meta(self) -> dict:
        return {"model": "custom encoder" if self._custom_encoder else self.model_name, "device": self.device}


@register
class BM25(_BM25):
    """BM25 chunk selection, sentence/paragraph-aligned chunks."""

    name = "bm25"


@register
class BM25Fixed(_BM25):
    """BM25 chunk selection, fixed-length chunks (ablation)."""

    name = "bm25_fixed"
    chunking = "fixed"


@register
class Embedding(_Embedding):
    """Embedding-similarity chunk selection, sentence/paragraph-aligned chunks."""

    name = "embedding"


@register
class EmbeddingFixed(_Embedding):
    """Embedding-similarity chunk selection, fixed-length chunks (ablation)."""

    name = "embedding_fixed"
    chunking = "fixed"
