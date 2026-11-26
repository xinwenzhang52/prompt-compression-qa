#!/usr/bin/env bash
# Run LongLLMLingua on the fixed 720-question core of dev (40 articles), answer with the
# configured model, analyze, and push the results.
#
#     bash experiments/run_longllmlingua.sh
#
# The method takes many seconds per question, so this can run for hours. It is safe to
# stop (Ctrl+C) and start again with the same command: nothing already done is repeated.
# It runs one retention level at a time (25%, then 50%, then 75%), so a stopped run still
# leaves complete levels behind.
#
# Environment variables: RATIOS (default "0.25 0.5 0.75"; e.g. RATIOS=0.25 for one level),
# WORKERS (parallel answer calls, default 4), PUSH=0 to skip the push.
set -euo pipefail
cd "$(dirname "$0")/.."

ONLY=data/eval_core_question_ids.json
WORKERS="${WORKERS:-4}"
read -r -a LEVELS <<< "${RATIOS:-0.25 0.5 0.75}"
PY=(python)
if command -v caffeinate >/dev/null 2>&1; then PY=(caffeinate -i python); fi   # keep a Mac awake

echo "== 1/4  Timing check: 5 pilot questions at 25% (the model is downloaded on first use, about 2.2 GB) =="
"${PY[@]}" experiments/run_compress.py --method longllmlingua --set pilot --ratios 0.25 --limit 5
python - <<'PY'
import json
from pcqa.config import load_config, resolve
from pcqa.data import load_question_ids, load_quality, select_questions
from pcqa.tokens import get_tokenizer

cfg = load_config()
path = resolve(cfg["results_dir"]) / "compressed" / "pilot" / "longllmlingua_r0.25.jsonl"
records = [json.loads(line) for line in open(path)]
per_token = sum(r["compress_time_s"] for r in records) / sum(r["input_tokens"] for r in records)
tok = get_tokenizer(cfg["tokenizer"])
ids = load_question_ids(resolve("data/eval_core_question_ids.json"))
pairs = select_questions(load_quality("dev", resolve(cfg["data_dir"])), ids)
tokens = {}
for article, _ in pairs:
    tokens.setdefault(article.article_id, tok.count(article.text))
total = sum(tokens[a.article_id] for a, _ in pairs)
hours = per_token * total / 3600
print(f"\nMeasured {sum(r['compress_time_s'] for r in records) / len(records):.1f} s per question on {records[0]['meta'].get('device', '?')}"
      f" (articles of {sum(r['input_tokens'] for r in records) / len(records):,.0f} tokens on average).")
print(f"Estimate for the dev core ({len(pairs)} questions): about {hours:.1f} hours per retention level.")
print("The estimate scales the measured time by article length; treat it as rough.")
print("To stop, press Ctrl+C; the same command continues later. RATIOS=0.25 runs one level only.\n")
PY

echo "== 2/4  Compress and answer on the dev core, one retention level at a time =="
"${PY[@]}" experiments/run_all.py --methods longllmlingua --set eval --only "$ONLY" --ratios "${LEVELS[@]}" --workers "$WORKERS"

echo "== 3/4  Analysis =="
python experiments/analyze.py --set eval

echo "== 4/4  Commit and push the results =="
if [ "${PUSH:-1}" = "1" ]; then
  git add results/answers results/analysis results/summary_eval.csv
  git commit -m "LongLLMLingua on the dev core (720 questions): answers and analysis" || echo "nothing new to commit"
  git pull --rebase
  git push
else
  echo "PUSH=0: results are in results/, not committed."
fi
echo "Done."
