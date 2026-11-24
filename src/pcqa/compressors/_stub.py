"""Placeholder base for methods that are registered but not implemented yet."""
from __future__ import annotations

from typing import ClassVar

from pcqa.compressors.base import Compressor


class StubCompressor(Compressor):
    is_stub: ClassVar[bool] = True
    owner: ClassVar[str] = "unassigned"

    def _compress(self, document: str, question: str, target_tokens: int) -> str:
        raise NotImplementedError(f"{self.name} is not implemented yet (owner: {self.owner})")
