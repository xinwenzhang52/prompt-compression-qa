# TA feedback

From the proposal discussion in the week of October 16-23, 2026, as noted by the team
afterwards. TA name and date: to fill in.

The final grading considers whether this feedback was addressed. Each row points to the
evidence in this repository. Numbers are for all 2,086 dev questions with Claude Haiku 5.5.

| # | Feedback | How we address it | Status and evidence |
|---|---|---|---|
| 1 | Compare 3-5 existing compression methods; a new algorithm is not required if the evaluation is thorough. | Seven kinds of method, plus two references (full article, no passage): truncation (start, end, both ends), retrieval chunk selection (BM25, embeddings), Selective Context, LLMLingua-2, LongLLMLingua, a question-focused LLM summary, and a custom combination. All run at 25%, 50%, and 75% kept. | Done. Results table in `README.md`; `results/summary_eval.csv`. |
| 2 | Use adaptive chunking that preserves complete sentences and meaningful context. | Retrieval methods use sentence/paragraph-aligned chunks; the `*_fixed` variants use fixed-length chunks for comparison. | Done. Code in `src/pcqa/compressors/retrieval.py`. Result: sentence-aligned chunks are better in one of six comparisons (embeddings at 75%, +1.6 points); the other five intervals include zero. See "sentence-aligned vs fixed-length" in `results/analysis/eval_haiku_v2/paired.csv`. |
| 3 | Consider a routing layer that picks a compression method per question (optional). | We measured how much a router could gain: an oracle that gives each question a method that answers it correctly. We also built two combined methods: `custom` (embedding retrieval, then LLMLingua-2) and `hybrid` (BM25, then LLMLingua-2). | Partly done. The oracle reaches 96.5% at 25% kept against 75.4% for the best single method (`oracle.csv`); it is an optimistic upper bound. `custom` is evaluated on all of dev; `hybrid` on the pilot set only. No router was trained. |
| 4 | Evaluate the full pipeline: accuracy, token usage, total cost, latency. | Every record stores the compression time and cost next to the answer model's tokens, latency, and cost; the summary reports end-to-end numbers. Latency is also measured one call at a time. | Done. `results/summary_eval.csv` (accuracy, tokens kept, compression time, cost), `results/latency/` (clean latency), and the two figures in `results/analysis/eval_haiku_v2/`. |
| 5 | Review related work; LongLLMLingua was recommended. | LongLLMLingua is one of the compared methods, alongside LLMLingua-2 and Selective Context. Related work is reviewed in the final report. | Done for the comparison: LongLLMLingua scores 70.5 / 75.4 / 77.9 and takes 22 to 45 s per question. The review is in the report. |
