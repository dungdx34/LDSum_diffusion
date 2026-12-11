#!/usr/bin/env bash
# 16_length_match.sh — diagnostic on EXISTING test outputs (no new decoding, ~10-20 min per dataset):
# cut every HyRe summary to the length of the LED summary of the same document (whole sentences, and exact
# words), rescore, bootstrap vs LED. Report: $OUT/LENGTH_MATCH.md
#   DATASETS="arxiv pubmed" CUDA_VISIBLE_DEVICES=0 bash run/16_length_match.sh
source "$(dirname "$0")/common.sh"
REPORT=$OUT/LENGTH_MATCH.md
source "$(dirname "$0")/pipe_lib.sh"
DATASETS=${DATASETS:-"arxiv pubmed booksum govreport"}
for ds in $DATASETS; do
  A=$OUT/outputs/${A_RUN:-v2frozenrp}_$ds/outputs.jsonl B=$OUT/outputs/base16krp_$ds/outputs.jsonl
  [[ -f $A && -f $B ]] || { echo "skip $ds: missing $A or $B"; continue; }
  for m in sentences words; do
    n=lenmatch${m}${A_RUN:-}_$ds
    python "$S/length_match.py" --a "$A" --b "$B" --out "$OUT/outputs/$n" --mode "$m" > /dev/null || continue
    [[ -f $OUT/scores/$n.json ]] || python "$S/rescore.py" --inputs "$OUT/outputs/$n/outputs.jsonl" --name "$n" \
        --out "$OUT/scores/$n" --raw_refs "$(refs "$ds" test)" "${BSA[@]}" > "$OUT/logs/$n.score.log" 2>&1 || { echo "score failed: $n"; continue; }
    report "\n## $ds: HyRe cut to the LED length ($m) — $(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(f\"words {d['mean_words_a_before']:.1f} -> {d['mean_words_a_after']:.1f}, LED {d['mean_words_b']:.1f}\")" "$OUT/outputs/$n/config.json")"
    compare "$ds test: length-matched HyRe ($m) vs LED  [A = HyRe cut, B = LED]" "$OUT/scores/$n.per_doc.csv" "$OUT/scores/base16krp_$ds.per_doc.csv"
  done
done
echo "report: $REPORT"; cat "$REPORT"
