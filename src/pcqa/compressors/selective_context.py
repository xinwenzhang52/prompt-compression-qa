"""Selective Context: remove the text units with the lowest self-information
(surprisal) under a small language model. Question-agnostic.

Owner: neural compressors.

Record the LM name, the unit (token / phrase / sentence), and the device in
`CompressionOutput.meta`.
"""
from __future__ import annotations

from pcqa.compressors import register
from pcqa.compressors._stub import StubCompressor


@register
class SelectiveContext(StubCompressor):
    name = "selective_context"
    owner = "neural compressors"
    question_aware = False
