#!/usr/bin/env bash
# run_all.sh — whole pipeline in dependency order. Each phase runs its jobs in parallel internally.
#   00 smoke test  ->  01 inference (GPU)  +  02 old-output scoring (GPU queue, in parallel with 01)
#   ->  02 new-output scoring  ->  03 analysis (CPU)  ->  04 efficiency (alone on a GPU)
# Optional, start separately whenever GPUs are free:  ./05_alpha_sweep.sh   ./06_train_variants.sh
set -e
D="$(cd "$(dirname "$0")" && pwd)"
for DS in pubmed arxiv govreport booksum; do DS=$DS bash "$D/00_smoke_test.sh"; done
bash "$D/01_infer.sh" && bash "$D/01b_backbone_diagnostics.sh" &  P1=$!
bash "$D/02_score.sh" old & P2=$!   # may share GPUs with 01; BERTScore is light
wait $P1; wait $P2 || true
bash "$D/02_score.sh" new
bash "$D/03_analysis.sh"
bash "$D/04_efficiency.sh"
echo "All done. Send me: $OUT/RESULTS_SUMMARY.md"
