#!/usr/bin/env bash
# status.sh — what is done, running, failed, and still to do (works across restarts and pods).
source "$(dirname "$0")/common.sh"
row() { printf "  %-28s %-8s %s\n" "$1" "$2" "$3"; }
show() { local n=$1 s; s=$(job_state "$n")
  case $s in
    running) row "$n" RUNNING "$(cat "$OUT/state/$n.running")";;
    failed)  row "$n" FAILED  "$(cat "$OUT/state/$n.failed")  log: $OUT/logs/$n.log";;
    done)    row "$n" done    "";;
    *)       row "$n" todo    "";;
  esac; }
echo "== 00 smoke test (once per project)"
for DS in pubmed arxiv govreport booksum; do
  [[ -f $OUT/state/smoke_$DS.done ]] && row "smoke_$DS" done "" || row "smoke_$DS" todo "DS=$DS bash run/00_smoke_test.sh"
done
echo "== 01 inference (GPU)"
for DS in pubmed arxiv govreport booksum; do have "${CKPT[$DS]:-}" && show "infer_$DS"; done
for K in "${!ABL[@]}"; do have "${ABL[$K]}" && show "infer_abl_$K"; done
have "${CKPT[arxiv]:-}" && show leak_arxiv
echo "== 01b backbone diagnostics"
for DS in pubmed arxiv govreport booksum; do have "${CKPT[$DS]:-}" || continue
  for J in led-init led-init-card hyre-card hyre-noprefix; do show "infer_${J}_$DS"; done; done
echo "== 02 scoring (light GPU)"
for N in "${!OLD[@]}"; do have "${OLD[$N]}" && show "score_$N"; done
for F in "$OUT"/outputs/*/outputs.jsonl; do
  case $(basename "$(dirname "$F")") in smoke_*|alpha_val_*) continue;; esac
  [[ -f $F ]] && show "score_$(basename "$(dirname "$F")")"; done
echo "== 04 efficiency (alone on a GPU)"; show efficiency
echo "== 06 training variants"; for V in "${TRAIN_VARIANTS[@]}"; do show "train_${TRAIN_DATASET}_${V%%:*}"; done
echo
echo "Next: jobs marked todo/FAILED are started by re-running the script of their section;"
echo "      done and running jobs are skipped automatically, e.g.  GPU_LIST=\"1\" bash run/01_infer.sh"
