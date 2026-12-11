#!/usr/bin/env bash
# 18_notags.sh — rescore EVERY finished test run of PubMed/arXiv with the sentence tags (<S>, </S>, <sent-sep>)
# removed from the generated summaries (same cleaning as the references), then bootstrap each vs LED (also cleaned).
# No decoding, minutes per run. Report: $OUT/NOTAGS.md
#   DATASETS="pubmed arxiv" RUNS="v2frozenrp v2frozennodiffrp v2gatedrp lenmatchwords" CUDA_VISIBLE_DEVICES=0 bash run/18_notags.sh
source "$(dirname "$0")/common.sh"
REPORT=$OUT/NOTAGS.md
source "$(dirname "$0")/pipe_lib.sh"
DATASETS=${DATASETS:-"pubmed arxiv"}
RUNS=${RUNS:-"v2frozenrp v2gatedrp"}
for ds in $DATASETS; do
  for r in base16krp $RUNS; do
    src=$OUT/outputs/${r}_$ds/outputs.jsonl n=${r}notags_$ds
    [[ -f $src ]] || { echo "skip $r $ds (no outputs yet)"; continue; }
    python "$S/strip_tags.py" --inputs "$src" --out "$OUT/outputs/$n" > "$OUT/logs/$n.strip.log" || continue
    [[ -f $OUT/scores/$n.json ]] || python "$S/rescore.py" --inputs "$OUT/outputs/$n/outputs.jsonl" --name "$n" \
        --out "$OUT/scores/$n" --raw_refs "$(refs "$ds" test)" "${BSA[@]}" > "$OUT/logs/$n.score.log" 2>&1 || { echo "score failed: $n"; continue; }
    report "- $ds \`$r\`: $(cat "$OUT/logs/$n.strip.log"); $(python -c "import json,sys;d=json.load(open(sys.argv[1]));s=d['scores'];print(f\"R1 {s['rouge1']:.2f} R2 {s['rouge2']:.2f} RLsum {s['rougeLsum']:.2f} BS {s.get('bs_f1',0):.2f} words {d.get('mean_gen_words')}\")" "$OUT/scores/$n.json")"
  done
  for r in $RUNS; do
    compare "$ds test, tags removed from every system: $r vs LED  [A = $r]" "$OUT/scores/${r}notags_$ds.per_doc.csv" "$OUT/scores/base16krpnotags_$ds.per_doc.csv"
  done
done
echo "report: $REPORT"; cat "$REPORT"
