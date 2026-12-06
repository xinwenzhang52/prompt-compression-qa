# Demo

A web page that runs the real pipeline on one question and compares compression methods
side by side: the answer, the tokens sent, the cost, the time, and a map of which parts
of the article each method kept.

## Start

From the repository root, after the setup steps in the main README (data downloaded,
`ANTHROPIC_API_KEY` in `.env`):

```bash
streamlit run demo/app.py
```

The page opens in the browser. Pick a question, choose how much of the article to keep,
choose the methods, and press **Run**.

## Before presenting

```bash
python demo/preflight.py
```

This runs every sample question through the live system at all three levels with the
default methods (75 API calls, a few cents, about a minute). It prints the answer and
the time for each, compares each answer with the saved evaluation run, and ends with
`READY` or a list of problems. It also saves each run as a backup (see below). Run it
the day before, and again on the network you will present on.

`python demo/preflight.py --model mock` checks everything except the API, with no cost.

```bash
python demo/save_passages.py
```

This saves the passages of the slow methods for the sample questions, so the page can
show their map and passage without running them live (see "What is live and what is
saved"). It calls no API, but loads each method's model: a few minutes, once.

## Reading the result

- **Cards.** One per method: a green "Correct" or red "Wrong", the letter the model chose, the
  tokens sent, the cost, and a tag that says where the result comes from (LIVE with the answer
  time, SAVED RESULT, or BACKUP OF A LIVE RUN).
- **Bars.** Each bar is the article from start to end, with the kept text in blue. For the first
  two sample questions an orange line marks the sentence that states the answer, and each row
  says whether the method kept that sentence. The sentence is set by hand in
  `demo/sample_inputs.json` (`answer_quote`); leave it out and the line is not drawn.
- **Details.** The table under the bars has the numbers behind the cards.

The text size is set by `baseFontSize` in `.streamlit/config.toml`.

## A three-minute script

1. **The task (20 s).** Long prompts cost money per token. The page shortens the article
   and shows what that does to the answer. Point at the three steps in the sidebar.
2. **"Answer near the end", 25% kept. Run.** Keeping the start answers wrongly; keeping
   the end and BM25 selection answer correctly, at about a third of the cost of the full
   article. The bars show why: the orange line (where the answer is stated) is outside
   the blue part of "Keep the start".
3. **"Answer near the start". Run.** Now keeping the end fails. Selection is still right,
   because it does not depend on where the answer is.
4. **"Needs the whole story". Run at 25%, then at 75%.** At 25% most methods fail; at 75%
   they recover. Compression has a price, and this is the kind of question that pays it.
5. **Tab "Results on the whole dev set".** These were not three lucky examples: the table
   has every method on all 2,086 dev questions, with confidence intervals and cost.
6. **If there is time:** add LLMLingua-2 or Selective Context to the methods. They show
   their saved evaluation answer for the same question, marked as saved, with the map of
   the words they kept.

## Running the slow methods live (for teammates)

The fast methods run live on any machine. The methods below load a large model or call
the API to compress, so by default the page shows their saved evaluation answer. To run
them live on a machine that can, turn on **Run slow methods live** in the sidebar and
pick them under "Methods to compare".

| Method | Needs | First run downloads | Compression time per question |
|---|---|---|---|
| Selective Context | `torch`, `transformers` | GPT-2, about 0.5 GB | about 8 s |
| LLMLingua-2 | `torch`, `llmlingua` | about 2.2 GB | about 11 s |
| Hybrid (BM25, then LLMLingua-2) | `torch`, `llmlingua` | the LLMLingua-2 model | about 6 s |
| Custom (embeddings + LLMLingua-2) | `torch`, `transformers`, `llmlingua` | the LLMLingua-2 model and a 0.1 GB embedding model | 15 to 30 s |
| LongLLMLingua | `torch`, `llmlingua` | TinyLlama, about 2.2 GB | about 2 minutes |
| LLM summary | `ANTHROPIC_API_KEY` | nothing | 10 to 20 s, and it costs more than sending the full article |

The times were measured on a 2-core machine with no GPU, on the 2,800-token sample
article; a laptop with a GPU is faster. All packages are in `requirements.txt`.

Memory: each selected method loads its own copy of its model and keeps it until the
page is stopped. LLMLingua-2, Hybrid, and Custom take 2 to 3 GB each, and LongLLMLingua
4 to 5 GB. Select the slow methods you want to show, not all of them at once.

Steps on your machine:

1. `git pull`, then `pip install -r requirements.txt`.
2. Make sure `data/raw/` has the QuALITY files (`python experiments/download_data.py`)
   and `.env` has your `ANTHROPIC_API_KEY`.
3. `streamlit run demo/app.py`.
4. Open **Setup check** at the bottom of the sidebar. It lists every method and says
   whether it is ready, will download a model first, or is missing a package.
5. Turn on **Run slow methods live** and select your methods. If a selected method still
   has to download a model, the sidebar says so, with the size, before you press Run.
6. Press **Run** once before presenting: the first run loads the model, later runs are faster.
7. Check your methods the same way as the defaults:
   `python demo/preflight.py --methods full bm25 llmlingua2 custom` (use your method names).

If a slow method fails while it runs live (a missing package, no disk space for the
model, no memory), the page shows its saved evaluation answer instead and says why.

For these methods the map of kept text is drawn in shades: they remove words inside
sentences, so each part of the bar is as strong as the share of its words that was
kept.

The LLM summary is left out of the page for now (`DEMO_EXCLUDED` in `src/pcqa/demo.py`).
Its saved results stay in `results/` for the experiments.

## What is live and what is saved

Every row in the result table has a **Source**:

| Source | Meaning |
|---|---|
| Live | Compressed and answered now, on this machine. |
| Saved (evaluation run) | Read from `results/answers`. Used for methods that load a large model to compress, unless "Run slow methods live" is on. The passage and its map are read from `results/compressed/<set>/` (the evaluation run's own passage) or, if the run did not keep it, from `results/compressed/demo/` (made by `save_passages.py`). The passage tab says which. With neither, the row has no map. |
| Backup of a live run (date) | An earlier live run on this machine, shown because the live run just failed. The reason is shown above the table. |
| Failed | Could not be run, and nothing saved was found. The reason is shown. |

The fast methods (full article, no passage, the three truncations, BM25, embeddings)
always run live. The column **Evaluation run** shows the saved answer to the same
question, so a live answer can be compared with the evaluation.

The no-passage baseline uses the stricter prompt `v3`, as in the evaluation.

## If something goes wrong

- **A method fails:** the other methods still finish, and the page says why the one failed.
- **The API cannot be reached:** the page waits at most 30 seconds, then shows a backup of
  an earlier live run if there is one (made by `preflight.py` or by any earlier Run), and
  says so. Backups are in `results/demo_backup/` and are not committed.
- **No API key:** only the mock answer model is offered, and the page says that its
  answers are placeholders.
- **As a last resort:** keep a screen recording of a full run, and say that it is a recording.

## Files

| File | What it is |
|---|---|
| `demo/app.py` | The page. |
| `demo/preflight.py` | The check to run before presenting. |
| `demo/save_passages.py` | Saves the slow methods' passages for the sample questions. |
| `demo/sample_inputs.json` | The sample questions, with a label and a note on what each one shows. |
| `src/pcqa/demo.py` | The logic behind both, tested in `tests/test_demo_logic.py` and `tests/test_demo_smoke.py`. |
| `.streamlit/config.toml` | Page settings (color, no toolbar). |
