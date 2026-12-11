#!/usr/bin/env bash
# =====================================================================================================
# 15_lentune_rp.sh — is the loss on PubMed/arXiv a LENGTH effect? (HyRe summaries are 15-37% longer there.)
#
# Length calibration done the SAME way for both systems, on VALIDATION only (fair):
#   for every beam length_penalty in LPS: decode the same 200 validation documents (stride 5) with
#     HyRe  = best frozen_rp checkpoint (selected earlier on validation), prefix on
#     LED   = the same checkpoint with --prefix_mode none (= LED-init, verified identical on all 4 datasets)
#   pick, PER SYSTEM, the length_penalty with the best mean(R-1, R-2, R-Lsum)  (same criterion as everywhere)
#   decode test with each system's own best value (length_penalty 1.0 = the existing test runs, reused)
#   bootstrap tuned HyRe vs tuned LED (+ length buckets), mean lengths
# Hugging Face beam search ranks hypotheses by logprob / length^lp:  lp < 1 -> shorter, lp > 1 -> longer.
#
#   PIPE_TAG=len_a GPU_LIST="0" TRACKS="arxiv_len govreport_len" nohup bash run/15_lentune_rp.sh > $OUT/pipeline_len_a.out 2>&1 &
#   PIPE_TAG=len_b GPU_LIST="0" TRACKS="pubmed_len booksum_len"  nohup bash run/15_lentune_rp.sh > $OUT/pipeline_len_b.out 2>&1 &
#   report: $OUT/PIPELINE_REPORT_LEN.md
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_LEN.md
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-len}
TRACKS=${TRACKS:-"arxiv_len pubmed_len booksum_len govreport_len"}
LPS=${LPS:-"0.5 0.75 1.0 1.5 2.0"}

best_lp() {   # best_lp SWEEPDIR SYSTEM -> length penalty with the best validation mean (1.0 if nothing scored)
  python - "$1" "$2" <<'PY'
import glob, json, os, sys
w, sysn = sys.argv[1], sys.argv[2]
best = None
for f in glob.glob(os.path.join(w, f"{sysn}_lp*.score.json")):
    lp = os.path.basename(f)[len(sysn) + 3: -len(".score.json")]
    s = json.load(open(f))["scores"]; m = (s["rouge1"] + s["rouge2"] + s["rougeLsum"]) / 3
    if best is None or m > best[0]:
        best = (m, lp)
print(best[1] if best else "1.0")
PY
}

len_table() {   # markdown table of the validation sweep
  python - "$1" <<'PY'
import glob, json, os, sys
w = sys.argv[1]; rows = []
for f in glob.glob(os.path.join(w, "*_lp*.score.json")):
    n = os.path.basename(f)[: -len(".score.json")]; sysn, lp = n.split("_lp")
    d = json.load(open(f)); s = d["scores"]
    rows.append((sysn, float(lp), s, (s["rouge1"] + s["rouge2"] + s["rougeLsum"]) / 3, d.get("mean_gen_words", float("nan")),
                 d.get("mean_ref_words", float("nan"))))
print("| system | length_penalty | R-1 | R-2 | R-Lsum | R-L | BS-F1 | mean(R1,R2,RLsum) | gen words | ref words |")
print("|---|---|---|---|---|---|---|---|---|---|")
for sysn, lp, s, m, gw, rw in sorted(rows):
    print(f"| {sysn} | {lp:g} | {s['rouge1']:.2f} | {s['rouge2']:.2f} | {s['rougeLsum']:.2f} | {s['rougeL']:.2f} | "
          f"{s.get('bs_f1', float('nan')):.2f} | {m:.2f} | {gw:.1f} | {rw:.1f} |")
PY
}

track_len() {
  local ds=$1 ck w=$OUT/lentune_rp/$1 lp
  ck=$(sweep_and_pick "$ds" frozen_rp) || { report "- $ds: no frozen_rp checkpoint"; return; }
  mkdir -p "$w"
  for lp in $LPS; do
    decode_valid "$ds" "hyre_lp$lp" "$w" infer_no_ddim.py --ckpt "$ck" --length_penalty "$lp"
    decode_valid "$ds" "led_lp$lp" "$w" infer_no_ddim.py --ckpt "$ck" --prefix_mode none --length_penalty "$lp"
  done
  local lh ll; lh=$(best_lp "$w" hyre); ll=$(best_lp "$w" led)
  report "\n## $ds: length calibration on validation (same grid, same criterion, both systems)\ncheckpoint \`$ck\`\n\n$(len_table "$w")\n\nselected: HyRe length_penalty = **$lh**, LED length_penalty = **$ll**"
  local sc=$OUT/scores a b
  if [[ $lh == 1.0 ]]; then a=$sc/v2frozenrp_$ds.per_doc.csv; else
    decode_test "$ds" "v2lenrp" infer_no_ddim.py --ckpt "$ck" --length_penalty "$lh"; a=$sc/v2lenrp_$ds.per_doc.csv; fi
  if [[ $ll == 1.0 ]]; then b=$sc/base16krp_$ds.per_doc.csv; else
    decode_test "$ds" "baselenrp" infer_no_ddim.py --ckpt "$ck" --prefix_mode none --length_penalty "$ll"; b=$sc/baselenrp_$ds.per_doc.csv; fi
  compare "$ds test: HyRe vs LED, EACH with its own length_penalty chosen on validation (HyRe $lh, LED $ll)  [A = HyRe]" "$a" "$b"
  [[ $ll != 1.0 ]] && compare "$ds test: LED with tuned length_penalty $ll vs LED default 1.0  [A = tuned]" "$b" "$sc/base16krp_$ds.per_doc.csv"
  [[ $lh != 1.0 ]] && compare "$ds test: HyRe with tuned length_penalty $lh vs HyRe default 1.0  [A = tuned]" "$a" "$sc/v2frozenrp_$ds.per_doc.csv"
  report "\nmean generated words on test: HyRe $(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('mean_gen_words'))" "${a%.per_doc.csv}.json" 2>/dev/null), LED $(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('mean_gen_words'))" "${b%.per_doc.csv}.json" 2>/dev/null)"
}

run_track() {
  case $1 in
    *_len) track_len "${1%_len}" ;;
    *) log "unknown track $1" ;;
  esac
  log "track $1 finished"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "15_lentune_rp.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline len started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS, LPS: $LPS\n"
declare -A QUEUE=()
i=0
for t in $TRACKS; do g=${GPUS[$((i % ${#GPUS[@]}))]}; QUEUE[$g]="${QUEUE[$g]:-} $t"; i=$((i + 1)); done
pids=()
for g in "${!QUEUE[@]}"; do
  ( GPU=$g; for t in ${QUEUE[$g]}; do log "GPU $g: track $t"; run_track "$t"; done ) &
  pids+=($!)
  log "GPU $g runs:${QUEUE[$g]}"
done
for p in "${pids[@]}"; do wait "$p"; done
report "\n# Pipeline len finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
