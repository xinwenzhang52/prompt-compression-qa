"""Compressor registry.

Add a method by writing a module in this package that defines a `Compressor`
subclass decorated with `@register`, then add the module name to `_MODULES`.
"""
from __future__ import annotations

from importlib import import_module

from pcqa.compressors.base import Compressor

_REGISTRY: dict[str, type[Compressor]] = {}

# One module per method family, so that people rarely edit the same file.
_MODULES = (
    "pcqa.compressors.baselines",
    "pcqa.compressors.retrieval",
    "pcqa.compressors.llmlingua2",
    "pcqa.compressors.longllmlingua",
    "pcqa.compressors.selective_context",
    "pcqa.compressors.hybrid",
    "pcqa.compressors.custom",
    "pcqa.compressors.llm_summary",
)


# Methods that are not swept over the retention ratios: they run once, at this ratio.
FIXED_RATIOS = {"full": 1.0, "no_passage": 0.0}
API_COMPRESSION_METHODS = frozenset({"llm_summary"})
# Append records for these methods so interrupted compression runs can resume.
# LongLLMLingua is local-model inference, not an API method, so it stays
# separate from API_COMPRESSION_METHODS.
CHECKPOINT_COMPRESSION_METHODS = frozenset({"llm_summary", "longllmlingua"})


def register(cls: type[Compressor]) -> type[Compressor]:
    name = getattr(cls, "name", None)
    if not name:
        raise ValueError(f"{cls.__name__} must define a class attribute `name`")
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"duplicate compressor name: {name}")
    _REGISTRY[name] = cls
    return cls


def _load_all() -> None:
    for module in _MODULES:
        import_module(module)


def available() -> list[str]:
    """Names of all registered methods, including those not implemented yet."""
    _load_all()
    return sorted(_REGISTRY)


def implemented() -> list[str]:
    """Names of the methods that are ready to run."""
    _load_all()
    return sorted(n for n, c in _REGISTRY.items() if not getattr(c, "is_stub", False))


def get_compressor(name: str, **kwargs) -> Compressor:
    _load_all()
    if name not in _REGISTRY:
        raise KeyError(f"unknown compressor {name!r}; available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name](**kwargs)


__all__ = ["API_COMPRESSION_METHODS", "CHECKPOINT_COMPRESSION_METHODS", "Compressor", "FIXED_RATIOS",
           "register", "available", "implemented", "get_compressor"]
