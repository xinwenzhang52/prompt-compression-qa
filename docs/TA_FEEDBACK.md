# TA feedback

From the proposal discussion in the week of October 16-23, 2026, as noted by the team
afterwards. TA name and date: to fill in.

The final grading considers whether this feedback was addressed, so keep the last
column current and point to the evidence (file, figure, or report section).

| # | Feedback | How we address it | Status |
|---|---|---|---|
| 1 | Compare 3-5 existing compression methods; a new algorithm is not required if the evaluation is thorough. | Five method families: truncation, retrieval chunk selection (BM25, embeddings), LLMLingua-2, LongLLMLingua, Selective Context. | truncation done; others to do |
| 2 | Use adaptive chunking that preserves complete sentences and meaningful context. | Retrieval methods use sentence/paragraph-aligned chunks; `*_fixed` variants give the fixed-length comparison. | implemented (`src/pcqa/compressors/retrieval.py`); ablation results to do |
| 3 | Consider a routing layer that picks a compression method per question (optional). | An oracle-routing upper bound computed from the results (accuracy if each question used a method that answered it correctly): `experiments/analyze.py` writes `oracle.csv`. The hybrid method is planned. | upper bound implemented; hybrid to do |
| 4 | Evaluate the full pipeline: accuracy, token usage, total cost, latency. | Every record stores compression time and cost next to the answer model's tokens, latency, and cost; the summary reports end-to-end numbers. | recording in place; no real runs yet |
| 5 | Review related work; LongLLMLingua was recommended. | LongLLMLingua is one of the compared methods; related work goes in the report. | to do |
