# Data

We use QuALITY v1.0.1 (HTML-stripped files) from the official repository,
https://github.com/nyu-mll/quality. The raw files are not committed. Download them with:

```bash
python experiments/download_data.py
```

This puts two files in `data/raw/` and checks their SHA-256 checksums:

| File | Articles | Questions | Hard | SHA-256 |
|---|---|---|---|---|
| `QuALITY.v1.0.1.htmlstripped.train` | 150 | 2,523 | 1,251 | `4011e995...f926ed` |
| `QuALITY.v1.0.1.htmlstripped.dev` | 115 | 2,086 | 1,065 | `99852d87...5b4fef` |

Things to know:

- Each article appears on **two lines** of a raw file, each with a different set of
  questions. `pcqa.data.load_quality` merges them. Group by `article_id`, not by line.
- Train and dev share no articles.
- Articles are about 1,800 to 6,000 words (median about 4,700).
- `gold_label` is 1-4 in the raw files; we map it to `A`-`D`.
- The test split has no public labels, so dev is our held-out set.
- For license terms see the QuALITY repository; each raw article record also has a
  `license` field.

## Files in this folder

Each file is a fixed list of question ids, with the seed that produced it.

| File | Split | Questions | Use | Rebuild with |
|---|---|---|---|---|
| `pilot_question_ids.json` | train | 50 (10 articles), seed 7 | pipeline checks and cost estimates; not for reported results | `python experiments/make_pilot.py` |
| `tune_question_ids.json` | train | 422 (25 articles, none from the pilot), seed 11 | chunk size, prompts, and other choices | `python experiments/make_question_set.py --split train --n-articles 25 --seed 11 --exclude data/pilot_question_ids.json --out data/tune_question_ids.json` |
| `eval_core_question_ids.json` | dev | 720 (40 articles), seed 13 | a fixed part of dev: used for the check with a second answer model, and meant for methods too slow for all of dev | `python experiments/make_question_set.py --split dev --n-articles 40 --seed 13 --out data/eval_core_question_ids.json` |

The held-out evaluation set (`eval`) is every dev question, so it needs no list.
Whole articles are taken because the confidence intervals resample articles.

## Preprocessing

There is no separate preprocessing step. `pcqa.data.load_quality` reads the raw files,
merges the two lines of each article, and maps the labels. The article text is used as
downloaded (HTML already stripped by the data set's authors). Compressed passages are
written by `experiments/run_compress.py` to `results/compressed/`, which is not committed
because it repeats the article text.
