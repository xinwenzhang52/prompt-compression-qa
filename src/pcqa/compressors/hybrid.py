"""Hybrid: retrieval chunk selection first (coarse), then LLMLingua-2 (fine).

Owner: neural compressors, after `bm25`/`embedding` and `llmlingua2` both work.

Sketch: give the coarse stage a budget larger than the final target (for example
twice the target), then let the fine stage compress its output down to
`target_tokens`. Build the two stages with `get_compressor(...)` in `setup()` and
call their `_compress` directly, so the total time is measured once by the base class.
Record the stage budgets in `CompressionOutput.meta`.
"""
from __future__ import annotations

from pcqa.compressors import register
from pcqa.compressors._stub import StubCompressor


@register
class Hybrid(StubCompressor):
    name = "hybrid"
    owner = "neural compressors"
    question_aware = True
