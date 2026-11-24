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

- `pilot_question_ids.json`: the fixed 50-question pilot set (train split, seed 7).
  Rebuild with `python experiments/make_pilot.py`.
