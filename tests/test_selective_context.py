import math
from types import SimpleNamespace

import pytest

from pcqa.compressors import get_compressor


def test_selective_context_preserves_source_order_and_unicode(make_compressor, monkeypatch):
    compressor = make_compressor("selective_context")
    compressor.ensure_setup()
    monkeypatch.setattr(compressor, "_model_tokenizer", lambda text, **kwargs: {
        "input_ids": [0, 1, 2, 3, 4],
        "offset_mapping": [(0, 5), (6, 7), (6, 7), (8, 13), (13, 14)],
    })
    monkeypatch.setattr(compressor, "_score_tokens", lambda ids: [2, 9, 1, 10, 0])

    result = compressor.compress("alpha \U0001F973 omega.", "unused question", 0.5)

    assert result.text == "\U0001F973 omega"
    assert result.output_tokens == result.target_tokens == 2


def test_scores_after_the_first_context_window():
    torch = pytest.importorskip("torch")
    compressor = get_compressor("selective_context")
    compressor._torch = torch
    compressor._context_tokens = 4
    compressor._stride = 2
    compressor._model_tokenizer = SimpleNamespace(bos_token_id=0)
    windows = []

    def fake_model(ids, *, use_cache):
        windows.append(ids[0].tolist())
        logits = torch.zeros(1, ids.shape[1], 8)
        logits[0, torch.arange(ids.shape[1]), ids[0] + 1] = 3.0
        return SimpleNamespace(logits=logits)

    compressor._model = fake_model
    scores = compressor._score_tokens([1, 2, 3, 4, 5, 6, 7])

    assert windows == [[0, 1], [0, 1, 2, 3], [2, 3, 4, 5], [3, 4, 5, 6]]
    assert scores == pytest.approx([math.log1p(7 * math.exp(-3))] * 7)
