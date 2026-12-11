#!/usr/bin/env bash
# 00 — smoke test (minutes) on ONE dataset; must pass before anything else.
#   DS=arxiv bash run/00_smoke_test.sh      # test another project (do it once per project!)
# Checks: the script runs inside the project, z_plan from one forward pass == z_plan from the DDIM loop,
# and prints the facts the paper needs (backbone, params, x0/eps, L_p, references truncated?).
source "$(dirname "$0")/common.sh"
DS=${DS:-pubmed}
if [[ -f $OUT/state/smoke_$DS.done && -z "${FORCE:-}" ]]; then echo "smoke test $DS already passed (FORCE=1 to rerun)"; exit 0; fi
O="$OUT/outputs/smoke_$DS"
[[ -d "${PROJ[$DS]}" ]] || { echo "STOP: project folder ${PROJ[$DS]} does not exist (check BASE/PROJ in config.sh)"; exit 1; }
have "${CKPT[$DS]}" || { echo "STOP: checkpoint ${CKPT[$DS]} not found"; exit 1; }
[[ -f "$(dirname "${CKPT[$DS]}")/training_args.json" ]] || { echo "STOP: training_args.json missing next to ${CKPT[$DS]}"; exit 1; }
echo "== smoke test $DS: project ${PROJ[$DS]}"
read -r -a SETA <<< "$(set_args "$DS")"; use_loader "$DS"
( cd "${PROJ[$DS]}" && export HYRE_REPO="${PROJ[$DS]}" PYTHONPATH="${PROJ[$DS]}:${PYTHONPATH:-}" && \
  CUDA_VISIBLE_DEVICES=${GPUS[0]} MASTER_PORT=29499 OPENAI_LOGDIR="$OUT/logs/smoke_$DS" \
  python "$S/infer_no_ddim.py" --ckpt "${CKPT[$DS]}" --split "$SPLIT_TEST" --batch_size 4 \
  --max_docs 16 --check_allclose 2 --out "$O" "${SETA[@]}" ) 2>&1 | tee "$OUT/logs/smoke_$DS.log"
[[ -f $O/config.json ]] || { echo "STOP: the run failed, see $OUT/logs/smoke_$DS.log"; exit 1; }
python - "$O/config.json" "$OUT/state/smoke_$DS.done" << 'PY'
import json, sys
c = json.load(open(sys.argv[1]))
print("\n==== facts for the paper ====")
for k in ["pretrained_primer", "hidden_size_d_model", "encoder_layers", "decoder_layers", "params_total",
          "params_non_backbone", "train.predict_xstart", "train.noise_schedule", "train.diffusion_steps",
          "train.schedule_sampler", "train.sequence_len", "zplan_shape_last_batch",
          "share_refs_hitting_label_cap", "seconds_per_doc"]:
    print(f"{k:32s} {c.get(k)}")
chk = c.get("allclose_checks", [])
worst = max((x["max_abs_diff_zplan"] for x in chk), default=None)
same = sum(x["identical_summaries"] for x in chk); tot = sum(x["batch_size"] for x in chk)
print(f"{'max |z_single - z_ddim|':32s} {worst}")
print(f"{'identical summaries':32s} {same}/{tot}")
if worst is None or worst > 1e-3 or same < tot:
    print("\nSTOP: z_plan depends on the DDIM loop (or outputs differ). Do not run the other steps; send this log.")
    sys.exit(1)
open(sys.argv[2], "w").write("ok\n")
print("\nPASS. Run the smoke test once for each of the other projects, then 01_infer.sh")
PY
