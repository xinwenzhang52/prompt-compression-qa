# Interface

Three things are fixed so that everyone can work in parallel: the compressor
interface, the tokenizer, and the two JSONL record formats.

## 1. Compressor

```python
from pcqa.compressors import get_compressor

compressor = get_compressor("trunc_head")
result = compressor.compress(document, question, target_ratio=0.5)
result.text, result.input_tokens, result.output_tokens, result.compress_time_s
```

To add a method, subclass `Compressor` and write `_compress`:

```python
from pcqa.compressors import register
from pcqa.compressors.base import Compressor
from pcqa.types import CompressionOutput

@register
class MyMethod(Compressor):
    name = "my_method"        # used in file names
    question_aware = True     # False if the output does not depend on the question

    def setup(self):          # optional: load models here, once
        ...

    def _compress(self, document, question, target_tokens):
        text = ...
        return text           # or CompressionOutput(text, aux_cost_usd=..., meta={...})
```

Rules:

- Write `_compress` only. The base class counts tokens and measures time, so every
  method is measured the same way.
- `target_tokens` is the budget, counted with the shared tokenizer. Aim for it. The
  actual count is measured and stored; the contract test allows 10% + 5 tokens over.
- Load models in `setup()`. Its time is stored separately as `setup_time_s` and is not
  part of `compress_time_s`.
- `compress_time_s` is uncached wall-clock time for one call of `_compress`. Do not
  cache inside `_compress`.
- If the method calls a paid API, return its cost in `aux_cost_usd`.
- Put anything worth knowing later (model name, device, chunk size) in `meta`.
- A question-agnostic method must ignore `question`. The runner compresses each article
  once per ratio and reuses the text and the measured time for its other questions.
- A method in the stub modules is finished when you replace `StubCompressor` with
  `Compressor` and delete `owner`.

Per-method settings (chunk size, model name, and so on) are constructor arguments. To
change one for the experiments and the demo together, add it to the config:

```yaml
method_params:
  bm25: {chunk_tokens: 96}
```

The values used are saved in each output file's `.meta.json`.

The query passed as `question` is the question text. Whether the four options are
added is one setting for all methods: `query_includes_options` in the config.

## 2. Tokenizer

All retention numbers use one tokenizer, `cl100k_base` (tiktoken). Its name is stored in
every record. `PCQA_TOKENIZER=regex` selects an offline word-level tokenizer for tests;
do not use it for reported results.

Billed tokens are separate: they come from the answer model's API response
(`api_input_tokens`, `api_output_tokens`).

## 3. Compressed record

One line per question x method x target ratio, in
`results/compressed/<set>/<method>_r<ratio>.jsonl` (for example `bm25_r0.50.jsonl`).

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | 1 |
| `question_id`, `article_id` | str | QuALITY ids |
| `method` | str | registry name |
| `target_ratio` | float | requested share of tokens to keep |
| `query` | str | the string given to the compressor |
| `compressed_text` | str | what the answer model will read |
| `input_tokens`, `output_tokens`, `target_tokens` | int | shared tokenizer |
| `actual_ratio` | float | `output_tokens / input_tokens` |
| `compress_time_s` | float | uncached wall-clock time of `_compress` |
| `aux_cost_usd` | float | cost of API calls made by the compressor |
| `tokenizer` | str | tokenizer name |
| `meta` | object | free-form details |

Each file has a `.meta.json` next to it with the setup time, platform, and settings.

## 4. Answer record

One line per question x method x target ratio x model, in
`results/answers/<set>/<model>_<prompt version>/<method>_r<ratio>.jsonl`
(for example `results/answers/eval/haiku_v2/bm25_r0.50.jsonl`).

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | 1 |
| `question_id`, `article_id`, `method`, `target_ratio` | | copied from the compressed record |
| `model` | str | API model id, or `mock` |
| `prompt_version` | str | see `src/pcqa/prompts.py` |
| `predicted` | str or null | `A`-`D`; null if the reply had no clear answer (counted as wrong) |
| `gold` | str | `A`-`D` |
| `correct`, `is_hard` | bool | |
| `input_tokens`, `output_tokens`, `compress_time_s`, `aux_cost_usd` | | copied from the compressed record |
| `api_input_tokens`, `api_output_tokens` | int or null | billed tokens |
| `answer_latency_s` | float | wall-clock time of the API call |
| `answer_cost_usd` | float or null | null until prices are set in the config |
| `raw_response` | str | the model's reply |
| `unsure` | bool | prompt v2: the answer was marked with `?`. Absent in older files |

End-to-end latency is `compress_time_s + answer_latency_s`. Total cost is
`aux_cost_usd + answer_cost_usd`.

## Changing the interface

Any change to a record format needs a new `SCHEMA_VERSION` (`src/pcqa/__init__.py`) and
a message to the team. Files with an old version are rejected on read.
