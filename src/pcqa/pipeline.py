"""The two pipeline steps, shared by the experiment scripts and the demo."""
from __future__ import annotations

from pcqa import SCHEMA_VERSION
from pcqa.answer import Answerer
from pcqa.compressors.base import Compressor
from pcqa.prompts import build_query
from pcqa.types import Article, CompressionResult, Question


def make_compressed_record(
    compressor: Compressor,
    question: Question,
    target_ratio: float,
    query: str,
    result: CompressionResult,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "question_id": question.question_id,
        "article_id": question.article_id,
        "method": compressor.name,
        "target_ratio": target_ratio,
        "query": query,
        "compressed_text": result.text,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "target_tokens": result.target_tokens,
        "actual_ratio": result.actual_ratio,
        "compress_time_s": result.compress_time_s,
        "aux_cost_usd": result.aux_cost_usd,
        "tokenizer": compressor.tokenizer.name,
        "meta": result.meta,
    }


def compress_question(
    compressor: Compressor,
    article: Article,
    question: Question,
    target_ratio: float,
    include_options: bool = False,
) -> dict:
    """Step 1: compress one article for one question. Returns a compressed record."""
    query = build_query(question, include_options)
    result = compressor.compress(article.text, query, target_ratio)
    return make_compressed_record(compressor, question, target_ratio, query, result)


def answer_question(answerer: Answerer, question: Question, compressed: dict) -> dict:
    """Step 2: answer one question from a compressed record. Returns an answer record."""
    if compressed["question_id"] != question.question_id:
        raise ValueError("compressed record and question do not match")
    out = answerer.answer(compressed["compressed_text"], question)
    return {
        "schema_version": SCHEMA_VERSION,
        "question_id": question.question_id,
        "article_id": question.article_id,
        "method": compressed["method"],
        "target_ratio": compressed["target_ratio"],
        "model": answerer.model_id,
        "prompt_version": answerer.prompt_version,
        "predicted": out.predicted,
        "gold": question.gold,
        "correct": out.predicted == question.gold,
        "is_hard": question.is_hard,
        "input_tokens": compressed["input_tokens"],
        "output_tokens": compressed["output_tokens"],
        "compress_time_s": compressed["compress_time_s"],
        "aux_cost_usd": compressed["aux_cost_usd"],
        "api_input_tokens": out.api_input_tokens,
        "api_output_tokens": out.api_output_tokens,
        "answer_latency_s": out.latency_s,
        "answer_cost_usd": out.cost_usd,
        "raw_response": out.raw_response,
        "unsure": out.unsure,
    }
