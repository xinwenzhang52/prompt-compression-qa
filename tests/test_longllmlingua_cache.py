"""The wrapper that lets llmlingua 0.2.2 (list-style cache) work with transformers 5 (Cache objects)."""
from types import SimpleNamespace

import pytest

from pcqa.compressors.longllmlingua import _LegacyCacheModel


class Layer:
    def __init__(self, keys, values):
        self.keys, self.values = keys, values


class NewStyleCache:
    def __init__(self, layers):
        self.layers = layers


def test_returned_cache_becomes_a_list_of_key_value_pairs():
    seen = {}

    def model(input_ids, past_key_values=None, **kwargs):
        seen["past"], seen["kwargs"] = past_key_values, kwargs
        return SimpleNamespace(logits="logits", past_key_values=NewStyleCache([Layer("k0", "v0"), Layer("k1", "v1")]))

    model.config = SimpleNamespace(max_position_embeddings=2048)
    wrapped = _LegacyCacheModel(model)
    response = wrapped("ids", attention_mask="mask", use_cache=True)
    assert response.past_key_values == [["k0", "v0"], ["k1", "v1"]] and response.logits == "logits"
    assert seen == {"past": None, "kwargs": {"attention_mask": "mask", "use_cache": True}}
    assert wrapped.config.max_position_embeddings == 2048  # everything else passes through


def test_old_style_cache_and_missing_cache_are_left_alone():
    old_style = [("k0", "v0")]  # transformers 4 returned pairs already
    wrapped = _LegacyCacheModel(lambda ids, past_key_values=None, **kw: SimpleNamespace(past_key_values=old_style))
    assert wrapped("ids").past_key_values is old_style
    wrapped = _LegacyCacheModel(lambda ids, past_key_values=None, **kw: SimpleNamespace(logits=1))
    assert wrapped("ids").logits == 1


def test_list_cache_is_converted_before_it_reaches_a_new_transformers():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if hasattr(transformers.DynamicCache, "from_legacy_cache"):
        pytest.skip("this transformers still takes the list form")
    seen = {}

    def model(ids, past_key_values=None, **kw):
        seen["past"] = past_key_values
        return SimpleNamespace(past_key_values=past_key_values)

    keys, values = torch.zeros(1, 2, 3, 4), torch.ones(1, 2, 3, 4)
    response = _LegacyCacheModel(model)("ids", past_key_values=[[keys, values], [keys + 2, values + 2]])
    assert isinstance(seen["past"], transformers.DynamicCache) and len(seen["past"].layers) == 2
    assert torch.equal(response.past_key_values[1][0], keys + 2) and torch.equal(response.past_key_values[0][1], values)
