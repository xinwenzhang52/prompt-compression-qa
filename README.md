# Adaptive Prompt Compression for Long-Document QA

COMS E6998-007, Fall 2026, Team 7: Jinyun Ye, Xinwen Zhang, Claire Liu.

Long-document question answering sends thousands of tokens that the answer does not
need. We compare prompt compression methods on QuALITY, end to end: accuracy,
tokens kept, and the time and cost of the whole pipeline, **including the compression
step itself**.

```
article + question -> compressor -> compressed article -> answer model -> score
                      (step 1)         (JSONL file)        (step 2)      (step 3)
```

Steps 1 and 2 share nothing but a JSONL file, so they can be developed and run
separately. The demo runs the same code as the experiments.

**Contents:** [Results](#results) · [Methods](#methods) · [Quick start](#quick-start) ·
[Environment](#environment) · [Run the demo](#run-the-demo) ·
[Reproduce the results](#reproduce-the-results) · [Run the pipeline](#run-the-pipeline) ·
[Tests](#tests) · [Performance](#performance) · [Error handling](#error-handling) ·
[Troubleshooting](#troubleshooting) · [Layout](#layout) · [Limitations](#limitations) ·
[Proposal and what was delivered](#proposal-and-what-was-delivered)

## Results

All 2,086 questions of the QuALITY dev split (115 articles), answered by Claude Haiku 5.5
(`claude-haiku-5-5`, thinking off, one-letter answer, prompt `v2`). Accuracy in percent.
The full table with confidence intervals is `results/summary_eval.csv`. A check with a
second answer model is [further down](#a-second-answer-model-claude-sonnet-55).

| Method | 25% kept | 50% kept | 75% kept | Compression time per question | API cost per 1,000 questions (25 / 50 / 75%) |
|---|---|---|---|---|---|
| Full article (upper reference) | | | 83.3 at 100% | none | $0.89 |
| No passage (lower reference) | | | 43.7 at 0% | none | $0.03 |
| Keep the start | 54.4 | 66.4 | 73.4 | 1 ms | $0.24 / $0.46 / $0.68 |
| Keep the end | 61.6 | 71.1 | 79.8 | 1 ms | $0.24 / $0.46 / $0.67 |
| Keep both ends | 60.5 | 70.4 | 78.1 | 2 ms | $0.24 / $0.46 / $0.67 |
| BM25 chunk selection | 71.2 | 78.4 | 81.8 | 4 ms | $0.23 / $0.45 / $0.66 |
| Embedding chunk selection | 72.4 | 79.5 | 82.1 | 56 ms | $0.24 / $0.45 / $0.66 |
| Selective Context | 35.0 | 69.9 | 79.3 | 3.1 to 4.0 s | $0.30 / $0.52 / $0.71 |
| LLMLingua-2 | 64.8 | 75.6 | 81.3 | 1.3 s | $0.27 / $0.47 / $0.66 |
| LongLLMLingua | 70.5 | 75.4 | 77.9 | 22.5 to 44.8 s | $0.24 / $0.45 / $0.65 |
| Custom (embedding retrieval + LLMLingua-2) | 72.8 | 76.4 | 80.7 | 2.5 to 4.2 s | $0.27 / $0.52 / $0.69 |
| LLM summary (question-focused) | 75.4 | 78.4 | 80.2 | 15 to 21 s | $2.54 / $3.37 / $3.75 |

How to read it:

- 95% intervals are about ±2 to ±3 points (article-level bootstrap, 2,000 resamples).
  `results/analysis/eval_haiku_v2/paired.csv` has the question-by-question comparisons.
- The cost is the API cost: the answer call, plus the compression calls for the LLM
  summary. Local compression (GPT-2, XLM-RoBERTa, TinyLlama, MiniLM) is counted as time,
  not money. Compression times were measured on the machine that ran each method, so
  compare their order of magnitude, not their second decimal.
- The no-passage reference uses prompt `v3`. With `v2` the model refused 45% of those
  questions and scored 25.7%, which understates what it knows without the article.
- With fixed-length chunks instead of sentence-aligned ones (`bm25_fixed`,
  `embedding_fixed`) the numbers are 71.3 / 78.8 / 80.8 and 72.8 / 79.1 / 80.5.

What we found:

1. **Methods that use the question win at small budgets.** At 25% kept, the five
   question-aware methods score 70.5 to 75.4; the methods that do not see the question
   score 35.0 to 64.8.
2. **Simple chunk selection matches the complex methods.** BM25 takes 4 ms per question
   and no model. It is within 2 points of the custom method at 25% and above it at 50%
   and 75%, and it is above LongLLMLingua at every budget.
3. **BM25 and embeddings are tied.** The difference is 0.2 to 1.2 points and its interval
   includes zero at every budget. Both are 7 to 11 points above the best truncation at
   25% and 50% kept (the notebook has these comparisons).
4. **The LLM summary is the most accurate at 25% but costs more than the full article**
   ($2.54 against $0.89 per 1,000 questions), because writing the summary is itself a call.
5. **Compression saves money, not time.** At 25% kept the API cost drops by about 74%,
   but the answer takes about half a second at every size
   (`results/latency/eval_haiku_v2_summary.csv`, 100 questions, one call at a time).
6. **Deleting single tokens is risky at small budgets.** Selective Context at 25% is below
   the no-passage reference, and 42% of its replies contain no answer letter.
7. **A router has room to help.** If each question could use a method that answers it
   correctly, accuracy at 25% would be 96.5% (`oracle.csv`). This is an upper bound and is
   optimistic, because some of those correct answers are lucky guesses.

Hard and easy questions, reported separately as proposed. QuALITY marks a question as
hard when annotators who had only a short time to skim the article got it wrong
(1,065 hard and 1,021 easy questions in dev). Accuracy in percent, hard / easy:

| Method | 25% kept | 50% kept | 75% kept |
|---|---|---|---|
| Full article | | | 76.2 / 90.6 at 100% |
| Keep the end | 55.9 / 67.7 | 64.2 / 78.3 | 74.0 / 85.9 |
| BM25 chunk selection | 62.5 / 80.2 | 69.9 / 87.3 | 74.2 / 89.8 |
| Embedding chunk selection | 64.4 / 80.8 | 72.2 / 87.1 | 73.5 / 91.0 |
| Selective Context | 29.2 / 41.0 | 61.2 / 78.9 | 71.9 / 87.0 |
| LLMLingua-2 | 55.6 / 74.4 | 65.8 / 85.8 | 73.2 / 89.7 |
| LongLLMLingua | 62.4 / 78.9 | 66.8 / 84.3 | 68.8 / 87.4 |
| Custom | 62.8 / 83.2 | 68.7 / 84.4 | 72.5 / 89.3 |
| LLM summary | 68.1 / 83.0 | 71.1 / 86.1 | 73.5 / 87.2 |

Hard questions lose more under compression: at 25% kept, BM25 is 13.7 points below the
full article on hard questions and 10.4 points below on easy ones. Every method and both
columns are in `results/summary_eval.csv` (`accuracy_hard`, `accuracy_easy`).

### A second answer model: Claude Sonnet 5.5

To check that the ranking does not depend on one answer model, we ran Claude Sonnet 5.5
(`claude-sonnet-5-5`) on `eval_core`, a fixed subset of dev (720 questions, 40 articles),
with the full article and three methods at 25% kept. Both models read exactly the same
passages and the same prompt. Accuracy in percent on those 720 questions:

| Setting | Haiku 5.5 | Sonnet 5.5 | API cost per 1,000 questions (Haiku / Sonnet) |
|---|---|---|---|
| Full article | 84.6 | 93.1 | $0.83 / $16.68 |
| Keep the end, 25% | 64.0 | 76.2 | $0.23 / $4.54 |
| BM25 chunk selection, 25% | 72.6 | 83.8 | $0.22 / $4.40 |
| Embedding chunk selection, 25% | 73.1 | 82.8 | $0.22 / $4.42 |

- **The ranking holds.** With Sonnet, chunk selection is 7.5 points (BM25, interval +4.1
  to +10.8) and 6.5 points (embeddings, +2.6 to +10.3) above the best truncation; with
  Haiku on the same questions the gaps are 8.6 and 9.0.
- **BM25 and embeddings are still tied**: -1.0 points with Sonnet (interval -3.6 to +1.7).
- **Compression still costs accuracy**: BM25 at 25% is 9.3 points below the full article
  with Sonnet and 11.9 points below with Haiku.
- **A larger model on a quarter of the text is not the cheaper route.** Sonnet with BM25
  at 25% (83.8) reaches about the accuracy of Haiku with the full article (84.6), at five
  times the cost.

Why only the 25% budget was run with Sonnet:

- **It is the budget that tests the question.** The check asks whether the ranking of
  methods depends on the answer model. The methods differ most at 25%: with Haiku on all
  of dev, chunk selection is 9.5 to 10.8 points above the best truncation at 25%, 7.3 to
  8.4 at 50%, and only 2.0 to 2.3 at 75%.
- **The subset could not resolve the 75% gap.** On 720 questions the interval of a paired
  difference is about ±3 to ±5 points (see the intervals above). A gap of about 2 points
  would most likely come out as "not significant" whatever the truth is, so that run
  would cost money without answering anything.
- **Cost.** Sonnet's input price is 20 times Haiku's. The 50% and 75% budgets for the same
  three methods would add about $47, and the project is already above the $60 budget of
  the proposal.

So the Sonnet result is claimed for 25% kept only. The 50% budget would be informative
(the expected gap is large enough to detect on 720 questions) and is left as future work.

Limits: one budget (25%), three methods, 720 questions, one run. The answers are in
`results/answers/eval_core/sonnet_v2/` and the summary in `results/summary_eval_core.csv`;
the Haiku column is the dev run restricted to the same questions (the notebook computes it).
Sonnet 5.5 does not accept the thinking value `disabled`; its setting for "does not think
before responding" is `between_tools` (see `experiments/config.yaml`).

![Accuracy by tokens kept](results/analysis/eval_haiku_v2/accuracy_vs_retention.png)

![Accuracy by cost](results/analysis/eval_haiku_v2/accuracy_vs_cost.png)

More in `results/`:

| File | What it holds |
|---|---|
| `results/summary_eval.csv` | one row per method and budget: accuracy, interval, tokens, time, cost |
| `results/analysis/eval_haiku_v2/` | the same summary, `paired.csv`, `oracle.csv`, and the two figures |
| `results/analysis/eval_haiku_v2/cases_r0.25.md` | example questions: successes and failures of BM25 at 25% |
| `results/analysis/eval_haiku_v2/evidence.csv` | whether the likely evidence chunk survived compression |
| `results/latency/` | latency measured one call at a time |
| `results/summary_eval_core.csv`, `results/answers/eval_core/sonnet_v2/` | the Sonnet 5.5 check on the 720-question subset |
| `results/answers/<set>/<model>_<prompt>/` | every model answer, one JSON line per question, with its settings in `.meta.json` |
| `notebooks/results.ipynb` | the tables and figures above, rebuilt from the saved answers |

## Methods

| Method | Name in the code | Uses the question | Model used to compress | Evaluated on |
|---|---|---|---|---|
| Full article | `full` | | none | dev, 2,086 |
| No passage | `no_passage` | | none | dev, 2,086 |
| Head / tail / head+tail truncation | `trunc_head`, `trunc_tail`, `trunc_headtail` | no | none | dev, 2,086 |
| BM25 chunk selection | `bm25`, `bm25_fixed` | yes | none | dev, 2,086 |
| Embedding chunk selection | `embedding`, `embedding_fixed` | yes | all-MiniLM-L6-v2 | dev, 2,086 |
| Selective Context | `selective_context` | no | GPT-2 | dev, 2,086 |
| LLMLingua-2 | `llmlingua2` | no | XLM-RoBERTa large (MeetingBank checkpoint) | dev, 2,086 |
| LongLLMLingua | `longllmlingua` | yes | TinyLlama 1.1B | dev, 2,086 |
| Custom | `custom` | yes | all-MiniLM-L6-v2 + XLM-RoBERTa large | dev, 2,086 |
| Question-focused LLM summary | `llm_summary` | yes | Claude Haiku 5.5 (API) | dev, 2,086 |
| Hybrid (BM25, then LLMLingua-2) | `hybrid` | yes | XLM-RoBERTa large | pilot only (50 questions at 25%); not in the results above |

Every method is tested at 25%, 50%, and 75% of the article's tokens, counted with one
shared tokenizer (`cl100k_base`). `*_fixed` uses fixed-length chunks; the plain name uses
sentence/paragraph-aligned chunks. Comparing the two is the chunking ablation.

Each method is one class with one method, `compress(document, question, target_ratio)`.
`docs/INTERFACE.md` describes the interface and the two JSONL record formats.

## Quick start

Five minutes, no API key, no model download:

```bash
git clone https://github.com/xinwenzhang52/prompt-compression-qa.git
cd prompt-compression-qa
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m pytest                                      # 195 tests pass, 6 are skipped
python experiments/download_data.py                   # QuALITY train + dev into data/raw
streamlit run demo/app.py                             # opens http://localhost:8501
```

Without an API key the demo offers only the mock answer model and says so. To get real
answers, add a key (next section) and start the page again.

A first pipeline run without a key, on the 50-question pilot set:

```bash
python experiments/run_compress.py --method trunc_head --set pilot
python experiments/run_answer.py   --method trunc_head --set pilot --model mock
python experiments/evaluate.py     --set pilot
```

`evaluate.py` prints one row per method and budget and writes `results/summary_pilot.csv`.
Rows with model `mock` are pipeline checks, not results.

## Environment

| Need | Details |
|---|---|
| Python | 3.10 or newer. Tested with 3.13 (and 3.10 for the fast methods and the demo). |
| Packages | `requirements.txt` (unpinned). `requirements-lock.txt` lists the exact versions the tests and the demo were last run with; use it if a newer release breaks something. |
| API key | Only for real answers and for the LLM summary. `cp .env.example .env`, then put `ANTHROPIC_API_KEY` in `.env`. The file is in `.gitignore`; never commit it. |
| Data | `python experiments/download_data.py` downloads two files (about 20 MB) and checks their SHA-256 checksums. See `data/README.md`. |
| Hardware | A laptop CPU is enough for truncation, BM25, embeddings, and the demo. The token-level methods run on CPU but are slow; LLMLingua-2, LongLLMLingua, and the custom method use an NVIDIA GPU or Apple MPS when there is one. |
| Disk | Model weights are downloaded from Hugging Face on first use: all-MiniLM-L6-v2 0.1 GB, GPT-2 0.5 GB, LLMLingua-2 2.2 GB, TinyLlama 2.2 GB. Only the methods you run are downloaded. |

API cost, at the prices in `experiments/config.yaml` (checked 2026-11-24):

| Run | Cost |
|---|---|
| One demo run, 5 methods on one question | under $0.01 |
| Pilot set, one method at one budget (50 questions) | about $0.01 to $0.05 |
| All of dev with the full article (2,086 questions) | $1.86 |
| All of dev with BM25 at 25 / 50 / 75% | $0.49 / $0.93 / $1.38 |
| All of dev with the LLM summary at 25% | $5.30 |
| Every Haiku dev run in this repository (39 runs, 81,354 answers) | about $54 |
| The Sonnet 5.5 check (4 runs of 720 questions) | $21.62 |

Everything except the answer step and the LLM summary runs offline once the data and the
model weights are on disk.

## Run the demo

```bash
streamlit run demo/app.py        # the page
python demo/preflight.py         # check everything before presenting
```

Pick a question, how many tokens to keep, and the methods to compare, then press **Run**.
The page runs the real pipeline and shows a card per method (correct or wrong, tokens,
cost, time), a map of which parts of the article each method kept, and a detail table.
Each card says whether it was run live or read from the saved evaluation run. A second
tab shows the results on all of dev.

What to expect with an API key, the first sample question, and 25% kept: the run finishes
in about two seconds; keeping the start is wrong, and the full article, keeping the end,
BM25, and embeddings are correct. Model answers can vary a little between runs.

`demo/sample_inputs.json` holds the five sample questions. `demo/README.md` has a
three-minute script, how to run the slow methods live, and what to do if something fails.

## Reproduce the results

**Without an API key.** Every model answer is saved in `results/answers/`, so the tables
and figures can be rebuilt from them in a few seconds:

```bash
python experiments/evaluate.py --set eval                  # writes results/summary_eval.csv
python experiments/analyze.py  --set eval --model haiku    # writes results/analysis/eval_haiku_v2/
pip install notebook && jupyter notebook notebooks/results.ipynb   # the same numbers, step by step
```

**From scratch, with an API key.** One command runs compression, answering, and the
summary for the fast methods:

```bash
python experiments/run_all.py --methods trunc_head trunc_tail trunc_headtail bm25 bm25_fixed embedding embedding_fixed --set eval --workers 8
python experiments/run_answer.py --method no_passage --set eval --model haiku --prompt v3 --workers 4
python experiments/analyze.py --set eval --model haiku
```

The token-level methods and the LLM summary are run one method at a time (see
[Run the pipeline](#run-the-pipeline)); they take hours on all of dev.

The Sonnet check on the subset (about $22):

```bash
for method in full trunc_tail bm25 embedding; do
  python experiments/run_compress.py --method "$method" --set eval_core --ratios 0.25
  python experiments/run_answer.py   --method "$method" --set eval_core --ratios 0.25 --model sonnet --workers 8
done
python experiments/evaluate.py --set eval_core
```

If a run reports rate-limit failures, run the same command again; it fills in what is
missing. In our run the passages were those of the Haiku dev run, restricted to the
subset (the token counts match for all 720 questions in each setting).

What is fixed, and where it is recorded:

| Setting | Value | Where |
|---|---|---|
| Data | QuALITY v1.0.1, HTML-stripped, with checksums | `experiments/download_data.py`, `data/README.md` |
| Question sets | fixed lists of question ids, with the seed that made them | `data/*.json`, `experiments/config.yaml` |
| Answer model | `claude-haiku-5-5`, thinking off, 16 output tokens (`claude-sonnet-5-5` for the subset check) | `experiments/config.yaml` |
| Prompt | `v2` (forced choice); `v3` for the no-passage reference only | `src/pcqa/prompts.py` |
| Budgets | 25%, 50%, 75% of `cl100k_base` tokens | `experiments/config.yaml` |
| Method settings | chunk size 128 tokens, BM25 k1 = 1.5 and b = 0.75, model names | `src/pcqa/compressors/`, and the `meta` field of every compressed record |
| Per-run settings | model id, prompt version, answer settings, prices, date | the `.meta.json` next to every answer file |
| Statistics | article-level bootstrap, 2,000 resamples, fixed seed | `src/pcqa/stats.py` |

Limits to reproduction:

- The answer model does not accept a temperature, so a rerun can change a small share of
  answers. The saved answers are the ones behind the reported numbers.
- The compressed passages (`results/compressed/`) are not committed, except for
  LongLLMLingua, because they repeat the article text. Compression is deterministic for
  truncation and BM25; the model-based methods can differ slightly across devices and
  library versions.
- `find_cases.py` needs the compressed files, so run it on a machine that has them.

### Question sets

| Set | Split | Questions | Use |
|---|---|---|---|
| `pilot` | train | 50 (10 articles) | pipeline checks, quick looks |
| `tune` | train | 422 (25 articles, none from the pilot) | chunk size, prompt, and other choices |
| `eval` | dev | 2,086 (all 115 articles) | held-out evaluation; run once, with final settings |
| `eval_core` | dev | 720 (40 articles) | a fixed part of dev: the check with a second answer model; also meant for methods too slow for all of dev |

Nothing is tuned on dev. The lists are in `data/` and can be rebuilt with
`experiments/make_pilot.py` and `experiments/make_question_set.py` (the seeds are stored
in each file).

### Answer prompt

The default prompt (`v2`) is forced choice: the model must always give a letter, and adds
a question mark when the passage lacks the evidence (`B?`). One call then gives accuracy
and the share of answers marked unsure. Prompt `v1` let the model refuse; a refusal
counted as wrong, which hurt truncation most. Answers are stored per prompt version
(`results/answers/<set>/haiku_v2/`), so the versions are never mixed.

## Run the pipeline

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

Use `--method selective_context` to run Selective Context. Its first run downloads
GPT-2 from Hugging Face. Compression runs locally and needs no API key. The same holds
for `llmlingua2`, `longllmlingua`, and `custom` with their own models.

Use `--method hybrid` to run BM25 retrieval followed by LLMLingua-2. Retrieval
uses up to twice the final token budget, capped at the midpoint between the final
and original lengths. Set `--param retrieval_method=embedding --tag embedding` to
try embedding retrieval instead. The output records both budgets and measures the
combined compression time.

### Truncation and question-focused summaries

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
and is recorded as `fallback_fill` in the metadata.

With a funded key, check the summarizer on three pilot questions at 25%:

```bash
python experiments/run_compress.py --method llm_summary --set pilot --ratios 0.25 --limit 3 --tag single-call-target-25
python experiments/run_answer.py --method llm_summary-single-call-target-25 --set pilot --ratios 0.25 --limit 3 --model haiku
```

On all of dev at 25%:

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

The no-passage reference with the stricter prompt `v3` (use `v3` for this baseline only):

```bash
python experiments/run_answer.py --method no_passage --set eval --model haiku --prompt v3 --workers 4
```

Trying another setting without overwriting earlier runs:

```bash
python experiments/run_compress.py --method bm25 --set tune --ratios 0.25 --param chunk_tokens=64 --tag c64
python experiments/run_answer.py   --method bm25-c64 --set tune --ratios 0.25 --model haiku --workers 8
```

## Tests

```bash
python -m pytest            # under a minute; needs no data, no internet, no API key
python -m pytest tests/test_demo_smoke.py -v
```

195 tests pass and 6 are skipped (contract tests that do not apply to question-aware
methods). Without `torch` installed, two more are skipped and 193 pass. The tests build a
small synthetic data set and use fake models, so they never download weights or call the API.

| Kind | Files | What they check |
|---|---|---|
| Unit | `test_tokens.py`, `test_retrieval.py`, `test_prompts.py`, `test_stats.py`, `test_io.py`, `test_data.py`, `test_demo_logic.py` | token counting and truncation, chunking and BM25 scores, prompt building and answer parsing, the bootstrap, record validation, data loading, the demo's logic |
| Contract | `test_compressors.py` | every registered method obeys the shared interface: stays within the budget, returns text from the article, records its time, rejects a bad ratio |
| Method | `test_hybrid.py`, `test_selective_context.py`, `test_longllmlingua_cache.py` | method-specific behavior, with small fake models |
| Integration | `test_pipeline.py`, `test_scripts.py` | compress, then answer, then evaluate, through the library and through the command-line scripts, including resuming an interrupted run |
| Demo smoke | `test_demo_smoke.py` | the page starts, runs every fast method, shows cards and maps, falls back when the API fails, and works without a key |

Run `python -m pytest` before you push.

## Performance

Measured on all of dev (`results/summary_eval.csv`) and one call at a time
(`results/latency/`):

- **Compression time spans four orders of magnitude**: 1 ms for truncation, 4 ms for BM25,
  56 ms for embeddings, 1 to 4 s for LLMLingua-2, Selective Context, and the custom
  method, and 22 to 45 s for LongLLMLingua.
- **The answer call takes about 0.5 s at every prompt size** when calls are made one at a
  time, so compression does not buy latency here; it buys cost, which falls in step with
  the tokens sent (about 74%, 50%, and 26% lower at 25%, 50%, and 75% kept).

What the code does to stay fast and cheap:

- **Compress once, answer many times.** Compressed passages are written to JSONL, so the
  answer step, a second prompt version, or another answer model reuse them without
  compressing again.
- **Runs resume.** `run_answer.py` and the API-based compression skip work that is already
  on disk, so an interrupted run of thousands of calls loses nothing.
- **Parallel API calls.** `--workers N` sends N questions at a time; the demo sends the
  prompts of all selected methods at once.
- **BM25 without a dependency or an index.** Scores are computed over the chunks of one
  article in a few milliseconds, with no stop-word list and no model.
- **One batch per question for embeddings.** The question and all chunks of the article
  are encoded in a single call to the model.
- **Models load once.** A compressor loads its weights on first use and keeps them; the
  demo caches compressors and API clients between runs; the tokenizer is cached.
- **Small replies.** Thinking is off and the reply is capped at 16 tokens, so the cost of
  a question is almost entirely its input tokens.
- **Honest timing.** Latencies recorded during parallel runs are distorted by rate
  limits, so `measure_latency.py` times calls one at a time with the methods interleaved.

Not done: the Batch API (half the price) and prompt caching were not used, and
compression is not batched across questions.

## Error handling

- **Inputs are checked where they enter.** A retention ratio outside (0, 1], an unknown
  method or question set, a missing data file, or a question id that is not in the split
  raises an error that names the problem and, where it helps, the fix.
- **Records are validated.** Every compressed and answer record is checked against the
  schema in `docs/INTERFACE.md` when it is read; a file from another schema version is
  rejected instead of being mixed in.
- **API failures do not lose work.** The client retries transient errors; answers are
  written as they arrive; rerunning the command continues from the last saved question.
- **Unparseable replies are counted, not hidden.** A reply with no answer letter is
  scored as wrong and reported as `unparsed_rate` in the summary.
- **The demo keeps going.** Each method runs on its own: if one fails, the others finish
  and the page says why. An API call waits at most 30 seconds; after that the page shows
  a backup of an earlier live run, or the saved evaluation answer, and labels it.
  Without a key it offers only the mock model and says its answers are placeholders.
- **Setup is checked before it matters.** `demo/preflight.py` and the page's "Setup check"
  report a missing key, package, data file, or model before you press Run.

## Troubleshooting

| Problem | What to do |
|---|---|
| `ModuleNotFoundError: No module named 'pcqa'` | Run `pip install -e .` in the repository root, in the same environment that runs the command. |
| `... not found. See data/README.md for download instructions.` | Run `python experiments/download_data.py`. |
| Checksum error after the download | Delete `data/raw/` and download again; the file was cut off or changed. |
| The demo offers only "mock" | `.env` is missing or has no `ANTHROPIC_API_KEY`. Copy `.env.example` to `.env`, add the key, and start the page again. |
| Authentication or credit error from the API | Check the key and the account balance, then rerun the same command; it resumes. |
| Rate-limit errors or very slow answers in a large run | Lower `--workers` (try 4, then 1). Do not read latency from parallel runs. |
| A run stopped half way | Rerun the same command. Finished questions are skipped. |
| First run of a method hangs for minutes | It is downloading model weights (up to 2.2 GB). Later runs start at once. |
| Out of memory with LLMLingua-2, the custom method, or LongLLMLingua | Run one method at a time and close other programs; use `--limit` for a short check; or run it on a machine with a GPU (for example Colab). |
| `ValueError: too many values to unpack` in LongLLMLingua | Update the repository: the wrapper in `src/pcqa/compressors/longllmlingua.py` handles the cache format of transformers 5. |
| Streamlit: "Port 8501 is already in use" | Another copy is running. Stop it, or use `streamlit run demo/app.py --server.port 8502`. |
| A slow method shows "No result" in the demo | It has no saved answer for that question (the hybrid method has none). Turn on "Run slow methods live", or leave that method out. |
| A slow method shows a card but no map | Only its answer was saved. Run `python demo/save_passages.py` once to save its passages. |
| A package update broke something | Install the tested versions: `pip install -r requirements-lock.txt`. |
| The numbers differ slightly from the table after a rerun | Expected: the answer model is not deterministic. The saved answers in `results/answers/` are the reported ones. |

`demo/README.md` has more on recovering during a live demo.

## Layout

```
README.md               this file
requirements.txt        dependencies; requirements-lock.txt has the tested versions
.env.example            placeholder settings; copy to .env (never committed)
src/pcqa/               shared library: interface, tokenizer, data, prompts, answer models,
                        pipeline, statistics, and the logic behind the demo
src/pcqa/compressors/   one module per method family
experiments/            config.yaml and the scripts for each step
demo/                   Streamlit page, sample questions, preflight check
data/                   question-id lists and data instructions; raw data is downloaded
results/                saved answers, summaries, analysis tables, figures
notebooks/              results.ipynb: tables and figures from the saved answers
docs/                   INTERFACE.md (read this first), TA_FEEDBACK.md
tests/                  unit, integration, and demo smoke tests
```

The page (`demo/app.py`) holds only layout; its logic is in `src/pcqa/demo.py`, and both
the demo and the experiments call the same compressors and the same answer code.

## Limitations

- One data set and multiple-choice questions only. Every method was run with Claude
  Haiku 5.5; Claude Sonnet 5.5 was run on a 720-question subset for three methods at 25%
  only. The token-level methods were not checked with the larger model, and the ranking
  may differ for open-ended answers.
- The answer model is not deterministic, and each configuration was run once on dev.
- Retrieval methods keep whole chunks, so they use a little less than the budget
  (about 24% at a 25% target); LLMLingua-2 undershoots more (22% at 25%). The summary
  records the share actually kept, and the first figure plots against it.
- The chunk size (128 tokens) and the BM25 parameters are defaults, not tuned values.
- Compression times come from different machines for different methods.
- The no-passage reference is 43.7% with prompt `v3`; with `v2` it is 25.7% because the
  model refused 45% of the questions.
- The evidence chunk in `find_cases.py` is a BM25 guess, not an annotation.
- The hybrid method was run on the pilot set only and is not part of the comparison.
- The routing upper bound is an oracle. No router was trained.

## Proposal and what was delivered

| Proposed (October 26) | Delivered | Where |
|---|---|---|
| End-to-end comparison of existing compression methods, counting the compression step's own time and cost | Done, on all 2,086 dev questions | [Results](#results), `results/summary_eval.csv` |
| Five methods: truncation; BM25 and embedding chunk selection; LLMLingua-2; LongLLMLingua; Selective Context | All five, at every budget | [Methods](#methods) |
| 25%, 50%, and 75% retention, actual token counts, an uncompressed baseline | Done; a no-passage reference was added | `actual_ratio` in the summary |
| A hybrid approach that combines methods, compared with the best single method | Two combinations were built. `custom` (embedding retrieval, then LLMLingua-2) is evaluated on all of dev: it ties the best single local methods at 25% and is below them at 50% and 75%. `hybrid` (BM25, then LLMLingua-2) was run on the pilot set only. A question-focused LLM summary was added as a sixth kind of method. | [Results](#results), `src/pcqa/compressors/custom.py`, `hybrid.py` |
| Tune on train, evaluate on held-out dev, report hard questions separately | Done | [Question sets](#question-sets), the hard / easy table |
| Accuracy, tokens kept, compression time, end-to-end latency and cost, including auxiliary API calls | Done. Local compression is reported as time and model size, not as money. | `results/summary_eval.csv`, `results/latency/`, [Environment](#environment) |
| Paired comparisons, document-level bootstrap intervals, accuracy-cost curves | Done | `paired.csv`, `src/pcqa/stats.py`, the two figures |
| Fixed-length against sentence-preserving chunking ablation | Done: sentence-aligned chunks are better in one of six comparisons | `paired.csv`, `notebooks/results.ipynb` |
| Failure analysis: missing evidence and distorted context | Done for BM25 at 25%, with a heuristic evidence chunk | `cases_r0.25.md`, `evidence.csv` |
| Interactive web demo showing compressed context, answers, tokens, cost, and latency | Done | `demo/`, [Run the demo](#run-the-demo) |
| Reproducible repository with configurations, results, tests, README and tutorial; a fresh-environment check | Done; the quick start and the rebuild of the results were checked in a fresh clone | this file |
| A labeled replay or recording in case the API fails | Done: the demo falls back to a labeled backup or saved answer | `demo/README.md` |
| Answer models: Claude Haiku 5.5, and Claude Sonnet 5.5 on a shared subset | Done. Haiku on all of dev for every method; Sonnet on a fixed 720-question subset for the full article, the best truncation, BM25, and embeddings at 25%. | [A second answer model](#a-second-answer-model-claude-sonnet-55) |
| Batch processing where suitable, within a $60 API budget | **Over budget:** about $54 for the Haiku runs and $21.62 for the Sonnet check, with parallel calls. The Batch API was not used. | [Environment](#environment) |

`docs/TA_FEEDBACK.md` lists the feedback from the proposal discussion and where each
point is addressed.

## Working together

1. Code against the interface in `docs/INTERFACE.md`.
2. Hand over work through JSONL files only.
3. Each method lives in its own module, and everyone commits their own work from their
   own account.
4. Run `python -m pytest` before you push.
