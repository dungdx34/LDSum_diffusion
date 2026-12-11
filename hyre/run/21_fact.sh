#!/usr/bin/env bash
# 21_fact.sh — faithfulness to the source (AlignScore nli_sp, SummaC-ZS) of every finished test run, the main model
# as system A (main model; PubMed/arXiv: the clean-target retrain). PubMed/arXiv: outputs with the sentence tags removed are used when they exist (<run>notags).
# Model paths: ALIGN_CKPT, ALIGN_BASE, NLI_MODEL (env, or the file $OUT/fact_models.env). Report: $OUT/FACT.md
#   CUDA_VISIBLE_DEVICES=0 DATASETS="booksum govreport arxiv pubmed" bash run/21_fact.sh
source "$(dirname "$0")/common.sh"
REPORT=$OUT/FACT.md
source "$(dirname "$0")/pipe_lib.sh"
[[ -f $OUT/fact_models.env ]] && source "$OUT/fact_models.env"
DATASETS=${DATASETS:-"booksum govreport arxiv pubmed"}
RUNS=${RUNS:-"base16krp v2frozenrp v2frozencleanrp v2gatedrp v2gatedcleanrp ledftrp ledftcleanrp v2staticrp qwen3-0.6b qwen3-1.7b"}
A_RUN=${A_RUN:-v2frozenrp}
if [[ -z ${ALIGN_CKPT:-} || -z ${ALIGN_BASE:-} || -z ${NLI_MODEL:-} ]]; then
  echo "factuality skipped: set ALIGN_CKPT, ALIGN_BASE, NLI_MODEL (or $OUT/fact_models.env)"; report "- factuality skipped: model paths not set"; exit 0
fi
pick() {   # pick RUN DS -> outputs.jsonl to score (tag-free version first)
  local f
  for f in "$OUT/outputs/${1}notags_$2/outputs.jsonl" "$OUT/outputs/${1}_$2/outputs.jsonl"; do [[ -f $f ]] && { echo "$f"; return; }; done
  return 1
}
for ds in $DATASETS; do
  report "\n## $ds: faithfulness to the full source"
  a=$A_RUN; [[ $ds == pubmed || $ds == arxiv ]] && [[ -f $OUT/outputs/v2frozencleanrp_$ds/outputs.jsonl ]] && a=v2frozencleanrp
  for r in $RUNS; do
    f=$(pick "$r" "$ds") || continue
    n=fact_${r}_$ds
    [[ -f $OUT/scores/$n.json ]] || python "$S/factuality.py" --outputs "$f" --source "${RAW_TEST[$ds]}" --out "$OUT/scores/$n" \
        --align_ckpt "$ALIGN_CKPT" --align_base "$ALIGN_BASE" --nli_model "$NLI_MODEL" --nltk_data "${NLTK:-}" > "$OUT/logs/$n.log" 2>&1 \
        || { report "- \`$r\`: FAILED (see logs/$n.log)"; continue; }
    report "- \`$r\` ($(basename "$(dirname "$f")")): $(python -c "import json,sys;print(json.load(open(sys.argv[1]))['scores'])" "$OUT/scores/$n.json")"
  done
  for r in $RUNS; do
    [[ $r == "$a" || ! -f $OUT/scores/fact_${r}_$ds.per_doc.csv ]] && continue
    { echo -e "\n### $ds: $a vs $r  [A = $a]\n\`\`\`"
      python "$S/bootstrap.py" --a "$OUT/scores/fact_${a}_$ds.per_doc.csv" --b "$OUT/scores/fact_${r}_$ds.per_doc.csv" --align idx --metrics alignscore summac_zs 2>&1
      echo '```'; } >> "$REPORT"
  done
done
echo "report: $REPORT"
