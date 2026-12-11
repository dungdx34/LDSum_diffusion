#!/usr/bin/env bash
# =====================================================================================================
# 26_pipeline_diffusion.sh — experiments on the role of the diffusion objective (paper: Section VII / ablations)
#   <ds>_probe    A+B  diffusion_probe.py on the main checkpoint (and B on the step-0 checkpoint): does the
#                      denoiser use the plan? do the diffusion and summarization gradients agree?  (no training)
#   booksum_aronly  C  summarization loss only (lambda_reason 0, lambda_diff 0): are both auxiliary losses redundant?
#   booksum_lamd001 / booksum_lamd03 / booksum_lamd1
#                   D  lambda_diff = 0.01 / 0.3 / 1.0 (main = 0.1, nodiff = 0): dose-response of the diffusion loss
#   <ds>_latent   E  STOCHASTIC plan with a diffusion prior (hyre_v2 prefix=latent): posterior(source, reference)
#                      in training, prior samples at inference; decoded with two sampling seeds and with latent 0
#   summary          dose-response table + training diagnostics of the latent model
# Tracks run on the GPUs of GPU_LIST, one queue per GPU:
#   PIPE_TAG=diff GPU_LIST="0 1" TRACKS="booksum_probe arxiv_probe booksum_aronly booksum_latent booksum_lamd001 booksum_lamd03 booksum_lamd1 arxiv_latent" \
#     nohup bash run/26_pipeline_diffusion.sh > $OUT/pipeline_diff.out 2>&1 &
#   then (after all tracks):  TRACKS=summary bash run/26_pipeline_diffusion.sh
#   report: $OUT/PIPELINE_REPORT_DIFF.md
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_DIFF.md
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-diff}
TRACKS=${TRACKS:-"booksum_probe arxiv_probe booksum_aronly booksum_latent booksum_lamd001 booksum_lamd03 booksum_lamd1 arxiv_latent"}
PROBE_DOCS=${PROBE_DOCS:-400}
sc=$OUT/scores

# main model of each dataset: training variant (train_v2/<ds>_<v>, sweep/<ds>_pl_<v>) and test run name
declare -A MAIN_V=([booksum]=frozen_rp [arxiv]=frozenclean_rp [pubmed]=frozenclean_rp [govreport]=frozen_rp)
declare -A MAIN_RUN=([booksum]=v2frozenrp [arxiv]=v2frozencleanrp [pubmed]=v2frozencleanrp [govreport]=v2frozenrp)
declare -A NODIFF_RUN=([booksum]=v2frozennodiffrp [arxiv]=v2nodiffcleanrp [pubmed]=v2nodiffcleanrp [govreport]=v2nodiffrp)
declare -A LEDFT_RUN=([booksum]=ledftrp [arxiv]=ledftcleanrp [pubmed]=ledftcleanrp [govreport]=ledftrp)
declare -A CLEAN=([booksum]="" [govreport]="" [arxiv]="--clean_targets 1" [pubmed]="--clean_targets 1")

decode_test_env() {   # decode_test_env DS RUNNAME "ENV=VAL ..." ARGS...  (infer_no_ddim.py with environment variables)
  local ds=$1 r=$2 envs=$3; shift 3
  local n=${r}_$ds
  # shellcheck disable=SC2086
  step "test_$n" "${PROJ[$ds]}" env $envs python "$S/infer_no_ddim.py" --split test --batch_size "$IBATCH" --out "$OUT/outputs/$n" "$@" || return 1
  [[ -f $OUT/scores/$n.json ]] && return 0
  step "score_$n" "$S" python "$S/rescore.py" --inputs "$OUT/outputs/$n/outputs.jsonl" --name "$n" \
      --out "$OUT/scores/$n" --raw_refs "$(refs "$ds" test)" "${BSA[@]}"
}

train_eval() {   # train_eval DS VARIANT RUNNAME TITLE TRAIN_ARGS...  -> trained, selected, decoded, scored
  local ds=$1 v=$2 run=$3 title=$4; shift 4
  train "$ds" "$v" "$@" || return 1
  local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return 1; }
  report "\n## $ds, $title\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  decode_test "$ds" "$run" infer_no_ddim.py --ckpt "$best"
  echo "$best"
}

vs_main() {   # vs_main DS RUN LABEL : bootstrap against the main model, the no-diffusion model and LED-ft
  local ds=$1 run=$2 lab=$3
  compare "$ds test: $lab vs HyRe main (lambda_diff 0.1)  [A = $lab]" "$sc/${run}_$ds.per_doc.csv" "$sc/${MAIN_RUN[$ds]}_$ds.per_doc.csv"
  [[ -f $sc/${NODIFF_RUN[$ds]}_$ds.per_doc.csv ]] && compare "$ds test: $lab vs HyRe without diffusion  [A = $lab]" \
      "$sc/${run}_$ds.per_doc.csv" "$sc/${NODIFF_RUN[$ds]}_$ds.per_doc.csv"
  compare "$ds test: $lab vs LED-ft  [A = $lab]" "$sc/${run}_$ds.per_doc.csv" "$sc/${LEDFT_RUN[$ds]}_$ds.per_doc.csv"
}

# ------------------------------------------------------------------ A + B
track_probe() {
  local ds=$1 v=${MAIN_V[$1]}
  local res=$OUT/train_v2/${ds}_$v best
  best=$(python "$S/v2/select_best.py" "$OUT/sweep/${ds}_pl_$v") || { report "- $ds probe: main model not found ($OUT/sweep/${ds}_pl_$v)"; return; }
  local vs; vs=$(proj_valid_split "$ds")
  local o=$OUT/analysis/diffusion_probe_$ds
  step "probe_$ds" "${PROJ[$ds]}" python "$S/diffusion_probe.py" --ckpt "$res/$best" --split "$vs" \
      --max_docs "$PROBE_DOCS" --batch_size 4 --out "$o" || return
  report "\n## $ds: diffusion probe, trained model (\`$best\`)\n\n$(sed 1,3d "$o/PROBE.md")"
  if [[ -f $res/ema_0.999_000000.pt ]]; then
    step "probe0_$ds" "${PROJ[$ds]}" python "$S/diffusion_probe.py" --ckpt "$res/ema_0.999_000000.pt" --split "$vs" \
        --max_docs 200 --batch_size 4 --parts B --out "${o}_step0" \
      && report "\n## $ds: diffusion probe B at initialisation (step 0)\n\n$(sed 1,3d "${o}_step0/PROBE.md")"
  fi
}

# ------------------------------------------------------------------ C, D
track_aronly() {
  local ds=$1
  # shellcheck disable=SC2086
  train_eval "$ds" aronly_rp v2aronlyrp "summarization loss only (lambda_reason 0, lambda_diff 0)" \
      --dec_mode frozen --repack 1 --lambda_reason 0 --lambda_diff 0 ${CLEAN[$ds]} >/dev/null || return
  vs_main "$ds" v2aronlyrp "AR only"
}

track_lamd() {   # track_lamd DS TAG VALUE
  local ds=$1 tag=$2 val=$3
  # shellcheck disable=SC2086
  train_eval "$ds" "lamd${tag}_rp" "v2lamd${tag}rp" "lambda_diff = $val" \
      --dec_mode frozen --repack 1 --lambda_diff "$val" ${CLEAN[$ds]} >/dev/null || return
  vs_main "$ds" "v2lamd${tag}rp" "lambda_diff $val"
}

# ------------------------------------------------------------------ E
track_latent() {
  local ds=$1 v=latent_rp
  local best
  # shellcheck disable=SC2086
  best=$(train_eval "$ds" "$v" v2latentrp "stochastic plan with a diffusion prior (prefix=latent), prior sample seed 0" \
      --prefix latent --dec_mode frozen --repack 1 --lambda_reason 0 --lambda_diff 0 ${CLEAN[$ds]} | tail -1) || return
  [[ -f $best ]] || return
  decode_test_env "$ds" v2latentseed1rp "HYRE_LATENT_SEED=1" --ckpt "$best"
  decode_test_env "$ds" v2latentzerorp "HYRE_LATENT_INFER=zero" --ckpt "$best"
  vs_main "$ds" v2latentrp "latent plan (prior sample)"
  [[ -f $sc/v2aronlyrp_$ds.per_doc.csv ]] && compare "$ds test: latent plan vs deterministic plan with the same losses (AR only)  [A = latent]" \
      "$sc/v2latentrp_$ds.per_doc.csv" "$sc/v2aronlyrp_$ds.per_doc.csv"
  compare "$ds test: prior sample, seed 1 vs seed 0  [A = seed 1]" "$sc/v2latentseed1rp_$ds.per_doc.csv" "$sc/v2latentrp_$ds.per_doc.csv"
  compare "$ds test: prior sample vs latent 0  [A = sample]" "$sc/v2latentrp_$ds.per_doc.csv" "$sc/v2latentzerorp_$ds.per_doc.csv"
  identity "$ds" v2latentrp v2latentseed1rp
  identity "$ds" v2latentrp v2latentzerorp
  report "\n### $ds: latent model, last validation (teacher-forced loss; posterior = oracle plan from the reference)\n\`\`\`\n$(grep '"event": "eval"' "$OUT/train_v2/${ds}_$v/log.jsonl" | tail -1)\n\`\`\`"
}

# ------------------------------------------------------------------ summary
track_summary() {
  report "\n## Dose-response of the diffusion loss (BookSum test)\n\`\`\`\n$(python - "$sc" <<'PY'
import json, os, sys
sc = sys.argv[1]
rows = [("0 (no diffusion)", "v2frozennodiffrp"), ("0.01", "v2lamd001rp"), ("0.1 (main)", "v2frozenrp"),
        ("0.3", "v2lamd03rp"), ("1.0", "v2lamd1rp"), ("AR only (lambda_p = lambda_d = 0)", "v2aronlyrp"),
        ("latent plan + diffusion prior", "v2latentrp"), ("LED-ft", "ledftrp")]
print(f"{'lambda_diff':36s} {'R-1':>6} {'R-2':>6} {'R-Lsum':>7} {'BS':>6} {'words':>6}")
for lab, r in rows:
    f = os.path.join(sc, f"{r}_booksum.json")
    if not os.path.exists(f):
        print(f"{lab:36s} (missing)"); continue
    d = json.load(open(f)); s = d["scores"]
    print(f"{lab:36s} {s['rouge1']:6.2f} {s['rouge2']:6.2f} {s['rougeLsum']:7.2f} {s.get('bs_f1', float('nan')):6.2f} {d.get('mean_gen_words', 0):6.1f}")
PY
)\n\`\`\`"
}

run_track() {
  case $1 in
    *_probe) track_probe "${1%_probe}" ;;
    *_aronly) track_aronly "${1%_aronly}" ;;
    *_lamd001) track_lamd "${1%_lamd001}" 001 0.01 ;;
    *_lamd03) track_lamd "${1%_lamd03}" 03 0.3 ;;
    *_lamd1) track_lamd "${1%_lamd1}" 1 1.0 ;;
    *_latent) track_latent "${1%_latent}" ;;
    summary) track_summary ;;
    *) log "unknown track $1" ;;
  esac
  log "track $1 finished"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "26_pipeline_diffusion.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline diffusion started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS\n"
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
report "\n# Pipeline diffusion finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
