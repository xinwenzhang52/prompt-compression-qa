# Adaptive Prompt Compression for Long-Document QA

COMS E6998-007, Fall 2026, Team 7: Jinyun Ye, Xinwen Zhang, Claire Liu.

Long-document question answering sends thousands of tokens that the answer does not
need. We compare existing prompt compression methods on QuALITY, end to end: accuracy,
tokens kept, and the time and cost of the whole pipeline, **including the compression
step itself**.

```
article + question -> compressor -> compressed article -> answer model -> score
                      (step 1)         (JSONL file)        (step 2)      (step 3)
```

Steps 1 and 2 share nothing but a JSONL file, so they can be developed and run
separately. The demo runs the same code as the experiments.

## Status

| Method | Name | Owner | Status |
|---|---|---|---|
| Full article (no compression) | `full` | evaluation | done |
| Head / tail / head+tail truncation | `trunc_head`, `trunc_tail`, `trunc_headtail` | evaluation | done |
| BM25 chunk selection | `bm25`, `bm25_fixed` | retrieval + demo | done |
| Embedding chunk selection | `embedding`, `embedding_fixed` | retrieval + demo | written; not yet run with the real embedding model |
| LLMLingua-2 | `llmlingua2` | neural compressors | to do |
| LongLLMLingua | `longllmlingua` | neural compressors | to do |
| Selective Context | `selective_context` | neural compressors | to do |
| Hybrid (retrieval, then LLMLingua-2) | `hybrid` | neural compressors | to do |

`*_fixed` uses fixed-length chunks; the plain name uses sentence/paragraph-aligned
chunks. Comparing the two is the chunking ablation.

No results with a real answer model exist yet.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
pip install -e .
python experiments/download_data.py      # QuALITY train + dev into data/raw, with checksums
cp .env.example .env                     # then put your API key in .env (never commit it)
python -m pytest                         # needs no data, no internet, no API key
```

## Run the pipeline

Check the pipeline without an API key (`--model mock` makes no API call):

```bash
python experiments/run_compress.py --method trunc_head --set pilot
python experiments/run_answer.py   --method trunc_head --set pilot --model mock
python experiments/evaluate.py     --set pilot
```

With a real model (put `ANTHROPIC_API_KEY` in `.env` first; try `--limit 3` on the first run):

```bash
python experiments/run_compress.py --method full --set pilot
python experiments/run_answer.py   --method full --set pilot --model haiku
python experiments/evaluate.py     --set pilot
```

One method at one retention level, for example BM25 at 25%:

```bash
python experiments/run_compress.py --method bm25 --set pilot --ratios 0.25
python experiments/run_answer.py   --method bm25 --set pilot --ratios 0.25 --model haiku
```

`run_answer.py` can be re-run safely; it skips questions that already have an answer.
Rows with model `mock` are pipeline checks, not results.

## Run the demo

```bash
streamlit run demo/app.py
```

Pick a question, a method, and how many tokens to keep, then press **Run**. Without
`ANTHROPIC_API_KEY` the demo offers only the mock answer model and says so on the page.

## Question sets

| Set | Split | Questions | Use |
|---|---|---|---|
| `pilot` | train | 50 (10 articles x 5, 25 hard) | pipeline checks, cost estimates, tuning |
| `eval` | dev | all 2,086 until a fixed list is chosen | held-out evaluation only |

Nothing is tuned on `eval`. The pilot list is in `data/pilot_question_ids.json` and can
be rebuilt with `python experiments/make_pilot.py` (seed 7).

## Layout

```
src/pcqa/            shared library: interface, tokenizer, data, prompt, answer models, stats
src/pcqa/compressors one module per method family
experiments/         config.yaml and the scripts for steps 1-3
demo/                Streamlit app and its sample questions
data/                pilot question list; raw data is downloaded, not committed
results/             answer files, summaries, figures (compressed text is not committed)
docs/                INTERFACE.md (read this first), TA_FEEDBACK.md
tests/               unit, integration, and demo smoke tests
```

## Working together

1. Code against the interface in `docs/INTERFACE.md`. Until a real method is ready, use
   `trunc_head` as a stand-in.
2. Hand over work through JSONL files only.
3. Each method lives in its own module, and everyone commits their own work from their
   own account.
4. Run `python -m pytest` before you push. A finished method is picked up by the
   contract test automatically.

## Known gaps

- The answer path has been run only with the mock model and a fake API client, not
  with the real API.
- The embedding methods run with the real model (`sentence-transformers/all-MiniLM-L6-v2`,
  downloaded on first use). The unit tests use a small fake encoder instead.
- Retrieval methods keep whole chunks, so they use a little less than the budget
  (about 23-24% at a 25% target). Plot against the actual retention, which is recorded.
- The chunk size (128 tokens) is a default, not a tuned value. Tune it on the pilot set only.
- The answer settings in `experiments/config.yaml` (thinking off, 16 output tokens) are a
  proposal. Agree on them as a team before the main evaluation, then keep them fixed.
- Batch processing for the answer step is not implemented.
- `requirements.txt` is not pinned yet; pin the tested versions before the final submission.
