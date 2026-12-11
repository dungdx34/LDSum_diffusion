#!/usr/bin/env bash
# 03 — CPU analysis after 02: significance (Step 3), length buckets (Step 4), examples (Step 5).
source "$(dirname "$0")/common.sh"
SC=$OUT/scores; AN=$OUT/analysis
boot() {  # name_a csv_a name_b csv_b out
  [[ -f $2 && -f $4 ]] || { echo "skip bootstrap $1 vs $3 (missing per-doc scores)"; return; }
  python "$S/bootstrap.py" --a "$2" --b "$4" --name_a "$1" --name_b "$3" --out "$5" > "${5%.json}.txt" 2>&1 &
}
for DS in pubmed arxiv govreport booksum; do
  boot HyRe-DDPM "$SC/hyre_$DS.per_doc.csv" LED-large "$SC/led_$DS.per_doc.csv" "$AN/boot_hyre_vs_led_$DS.json"
done
for DS in pubmed arxiv govreport booksum; do
  boot HyRe-DDPM "$SC/hyre_$DS.per_doc.csv" LED-init "$SC/led-init_$DS.per_doc.csv" "$AN/boot_hyre_vs_ledinit_$DS.json"
  boot HyRe-card "$SC/hyre-card_$DS.per_doc.csv" LED-init-card "$SC/led-init-card_$DS.per_doc.csv" "$AN/boot_hyrecard_vs_ledinitcard_$DS.json"
  boot HyRe-DDPM "$SC/hyre_$DS.per_doc.csv" HyRe-noprefix "$SC/hyre-noprefix_$DS.per_doc.csv" "$AN/boot_hyre_vs_noprefix_$DS.json"
done
for K in nomem lp256 chunk1024 nodiff; do
  boot HyRe-DDPM "$SC/hyre_arxiv.per_doc.csv" "abl_$K" "$SC/abl_${K}_arxiv.per_doc.csv" "$AN/boot_hyre_vs_abl_$K.json"
done
boot alpha0.1 "$SC/hyre-alpha0.1_arxiv.per_doc.csv" alpha0 "$SC/hyre_arxiv.per_doc.csv" "$AN/boot_alpha01_vs_alpha0_arxiv.json"
wait

for DS in pubmed arxiv govreport booksum; do
  [[ -f $SC/hyre_$DS.per_doc.csv ]] || continue
  OTH=()
  [[ -f $SC/led_$DS.per_doc.csv ]] && OTH+=("LED-large=$SC/led_$DS.per_doc.csv")
  [[ -f $SC/bart_$DS.per_doc.csv ]] && OTH+=("BART=$SC/bart_$DS.per_doc.csv")
  python "$S/length_buckets.py" --base "$SC/hyre_$DS.per_doc.csv" --base_name HyRe-DDPM --others "${OTH[@]}" \
    --metric rouge1 > "$AN/length_$DS.txt" 2>&1
  if [[ -f $OUT/outputs/hyre_$DS/outputs.jsonl ]] && have "${OLD[led_$DS]:-}"; then
    (cd "$S" && python "$S/select_examples.py" --hyre "$OUT/outputs/hyre_$DS/outputs.jsonl" --led "${OLD[led_$DS]}" \
      --k 2 --out "$AN/examples_$DS.tex" > "$AN/examples_$DS.txt" 2>&1)
  fi
done
python "$S/collect_results.py" --out_dir "$OUT"
echo "Summary: $OUT/RESULTS_SUMMARY.md"
