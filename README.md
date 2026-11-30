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
| No passage (question and options only) | `no_passage` | evaluation | done |
| Head / tail / head+tail truncation | `trunc_head`, `trunc_tail`, `trunc_headtail` | evaluation | done |
| BM25 chunk selection | `bm25`, `bm25_fixed` | retrieval + demo | done |
| Embedding chunk selection | `embedding`, `embedding_fixed` | retrieval + demo | done |
| LLMLingua-2 | `llmlingua2` | neural compressors | to do |
| LongLLMLingua | `longllmlingua` | neural compressors | to do |
| Selective Context (token-level GPT-2) | `selective_context` | neural compressors | done |
| Hybrid (retrieval, then LLMLingua-2) | `hybrid` | neural compressors | Implemented; 25% pilot compression complete (50/50) |
| Question-focused LLM summarization | `llm_summary` | neural compressors | done; Claude Haiku 5.5 compression and QA, 25/50/75% eval complete (2,086/2,086 each) |

`*_fixed` uses fixed-length chunks; the plain name uses sentence/paragraph-aligned
chunks. Comparing the two is the chunking ablation.

See `results/` for the saved pilot and dev runs. Coverage varies by method and retention target.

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

Check the pipeline without an API key using local compression and the mock answer model:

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

Use `--method selective_context` to run Selective Context. Its first run downloads
GPT-2 from Hugging Face. Compression runs locally and needs no API key.

Use `--method hybrid` to run BM25 retrieval followed by LLMLingua-2. Retrieval
uses up to twice the final token budget, capped at the midpoint between the final
and original lengths. Set `--param retrieval_method=embedding --tag embedding` to
try embedding retrieval instead. The output records both budgets and measures the
combined compression time.

`run_answer.py` can be re-run safely; it skips questions that already have an answer.

### Evaluate truncation and question-focused summaries

Truncation runs locally. For `llm_summary`, Claude reads each original article and
question and writes a summary within the shared token budget. The answer model
gets only the resulting passage, the question, and the options. Both API stages
use `ANTHROPIC_API_KEY`. Summarization and answering usage are recorded separately
and both costs count toward the end-to-end total.

The final summarizer uses Claude Haiku 5.5 (`claude-haiku-5-5`) for compression.
It splits long articles into sentence-aligned sections of about 2,000 `cl100k_base`
tokens, allocates the requested retention budget across sections, and makes one
summary call per section. If a draft is short, it fills the remaining budget with
source sentences that overlap with the question; this avoids extra expansion calls
and is recorded as `fallback_fill` in the metadata. The answer stage also uses
Claude Haiku 5.5, and compression and answering costs are recorded separately.

With a funded key, check the summarizer on three pilot questions at 25%:

```bash
python experiments/run_compress.py --method llm_summary --set pilot --ratios 0.25 --limit 3 --tag single-call-target-25
python experiments/run_answer.py --method llm_summary-single-call-target-25 --set pilot --ratios 0.25 --limit 3 --model haiku
```

For a 25% dev comparison, the repo already contains answers for `trunc_head`.
Generate any missing truncation files with `run_compress.py --method trunc_tail
--set eval --ratios 0.25` and the same command for `trunc_headtail`. Then use
the same 2,086 questions and answer model for the remaining methods:

```bash
python experiments/run_compress.py --method llm_summary --set eval --ratios 0.25
for method in trunc_tail trunc_headtail llm_summary; do
  python experiments/run_answer.py --method "$method" --set eval --ratios 0.25 --model haiku || break
done
python experiments/evaluate.py --set eval
python experiments/analyze.py --set eval --model haiku
```

Summary compression saves one question at a time. Rerun the same command to
resume. Run one compression process per output file, and use a new `--tag` when
changing the summarizer settings. Omit `--ratios 0.25` from the compression and
answer commands to sweep all three retention targets.

### Batch runs and analysis

Several methods, all ratios, baselines, and the summary with one command:

```bash
python experiments/run_all.py --methods bm25 embedding --set pilot              # small set
python experiments/run_all.py --methods bm25 embedding --set eval --workers 8   # all of dev
```

Then compare the methods and draw the figures (no API calls):

```bash
python experiments/analyze.py --set eval
```

It writes `results/analysis/<set>_<model>_<prompt>/` with the summary, question-by-question
comparisons with article-level confidence intervals, the routing upper bound, and two
figures (accuracy against tokens kept, and against cost).

Error analysis and example questions (no API calls; needs the compressed files, so run it
on the machine that ran the experiments):

```bash
python experiments/find_cases.py --set eval --ratio 0.25
```

Clean latency numbers (one call at a time, no retries, methods interleaved):

```bash
python experiments/measure_latency.py --set eval --n 100
```

The no-passage floor with the stricter prompt `v3` (use `v3` for this baseline only):

```bash
python experiments/run_answer.py --method no_passage --set eval --model haiku --prompt v3 --workers 4
```

`--workers` sends several questions at a time. Use `--workers 1` (the default) when you
want latency numbers, because parallel calls can slow each other down.

Trying another setting without overwriting earlier runs:

```bash
python experiments/run_compress.py --method bm25 --set tune --ratios 0.25 --param chunk_tokens=64 --tag c64
python experiments/run_answer.py   --method bm25-c64 --set tune --ratios 0.25 --model haiku --workers 8
```
Rows with model `mock` are pipeline checks, not results.

## Run the demo

```bash
streamlit run demo/app.py        # the page
python demo/preflight.py         # check everything before presenting
```

Pick a question, how many tokens to keep, and the methods to compare, then press **Run**.
The page runs the real pipeline and shows the answers side by side with the tokens sent,
the cost, the time, and a map of which parts of the article each method kept. Each row
says whether it was run live or read from the saved evaluation run. Without
`ANTHROPIC_API_KEY` the page offers only the mock answer model and says so.

`demo/README.md` has a three-minute script and what to do if something fails.

## Question sets

| Set | Split | Questions | Use |
|---|---|---|---|
| `pilot` | train | 50 (10 articles) | pipeline checks, quick looks |
| `tune` | train | 422 (25 articles, none from the pilot) | chunk size, prompt, and other choices |
| `eval` | dev | 2,086 (all 115 articles) | held-out evaluation; run once, with final settings |
| `eval_core` | dev | 720 (40 articles) | methods too slow for all of dev; every method is compared here |

Nothing is tuned on dev. The lists are in `data/` and can be rebuilt with
`experiments/make_pilot.py` and `experiments/make_question_set.py` (the seeds are stored
in each file).

## Answer prompt

The default prompt (`v2`) is forced choice: the model must always give a letter, and adds
a question mark when the passage lacks the evidence (`B?`). One call then gives accuracy
and the share of answers marked unsure. Prompt `v1` let the model refuse; a refusal
counted as wrong, which hurt truncation most. Answers are stored per prompt version
(`results/answers/<set>/haiku_v2/`), so the two are never mixed.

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
4. Run `python -m pytest` before you push. Compressor contract tests run offline.
   Use pilot runs to exercise LLMLingua methods with real model weights.

## Known gaps

- Prompt `v2` has been tested with a fake API client only. Check it on the pilot before
  a large run: the unsure rate for truncation at 25% should be near the refusal rate
  seen with `v1` (13 of 50).
- The embedding methods run with the real model (`sentence-transformers/all-MiniLM-L6-v2`,
  downloaded on first use). The unit tests use a small fake encoder instead.
- Retrieval methods keep whole chunks, so they use a little less than the budget
  (about 23-24% at a 25% target). Plot against the actual retention, which is recorded.
- The chunk size (128 tokens) is a default, not a tuned value. Tune it on the pilot set only.
- The answer settings in `experiments/config.yaml` (thinking off, 16 output tokens) are a
  proposal. Agree on them as a team before the main evaluation, then keep them fixed.
- The answer step uses parallel calls, not the Batch API (which is half the price).
- Latencies recorded during parallel runs (`e2e s` in the summary of large runs) are
  distorted by rate limits. Report latency from `measure_latency.py` instead.
- With prompt `v2` the model still refused on 45% of the no-passage questions, so that
  row (25.7%) is a lower bound, not the true floor. Prompt `v3` is meant to fix this.
- The evidence chunk in `find_cases.py` is a BM25 guess, not an annotation.
- `requirements.txt` is not pinned yet; pin the tested versions before the final submission.
