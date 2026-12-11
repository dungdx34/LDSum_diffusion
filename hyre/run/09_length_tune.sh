#!/usr/bin/env bash
# 09 — length calibration on VALIDATION, done the same way for both systems (fair):
# decode the same ~200 validation documents with several beam length penalties and pick, per system,
# the value with the best mean of R-1 / R-2 / R-Lsum. Then use that value on test.
#   DS=booksum V2_CKPT=$OUT/train_v2/booksum_frozen/ema_0.999_000500.pt bash run/09_length_tune.sh
#   LPS="0.6 0.8 1.0 1.2" (default)   BATCH=8   GPU_LIST / SLOTS_PER_GPU as usual
# length_penalty < 1 -> shorter summaries, > 1 -> longer (Hugging Face beam search: score / length^lp).
source "$(dirname "$0")/common.sh"
DS=${DS:?set DS}
V2_CKPT=${V2_CKPT:?set V2_CKPT=<v2 checkpoint chosen on validation>}
LPS=${LPS:-0.6 0.8 1.0 1.2}
STRIDE=${STRIDE:-5}; MAXD=${MAX_DOCS:-200}
W=$OUT/lentune/$DS; mkdir -p "$W"
read -r -a SETA <<< "$(set_args "$DS")"; use_loader "$DS"
SUB=(--split "$SPLIT_VALID" --stride "$STRIDE" --max_docs "$MAXD" --batch_size "$BATCH" "${SETA[@]}")
for LP in $LPS; do
  launch "lentune_${DS}_v2_lp$LP" "${PROJ[$DS]}" python "$S/infer_no_ddim.py" --ckpt "$V2_CKPT" "${SUB[@]}" \
    --length_penalty "$LP" --out "$W/v2_lp$LP"
  launch "lentune_${DS}_led_lp$LP" "${PROJ[$DS]}" python "$S/infer_led.py" --ckpt "${CKPT[$DS]}" "${SUB[@]}" \
    --decoding hyre --length_penalty "$LP" --out "$W/led_lp$LP"
done
wait_all || echo "some decoding jobs failed; scoring the finished ones"
read -r -a BS <<< "$(bs_args)"
REFS=$OUT/refs/${DS}_valid.jsonl; mkdir -p "$OUT/refs"
[[ -f $REFS ]] || python "$S/export_refs.py" --input "${RAW_VALID[$DS]}" --out "$REFS"
for F in "$W"/*/outputs.jsonl; do
  D=$(dirname "$F"); N=$(basename "$D")
  [[ -f $D/config.json ]] || continue
  [[ -f $W/$N.score.json ]] && continue
  launch "lentunescore_${DS}_$N" "$S" python "$S/rescore.py" --inputs "$F" --name "$N" --out "$W/$N.score" --raw_refs "$REFS" "${BS[@]}"
done
wait_all
python - "$W" <<'PY' | tee "$W/LENTUNE.md"
import glob, json, os, sys
w = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(w, "*.score.json"))):
    n = os.path.basename(f)[:-len(".score.json")]
    d = json.load(open(f)); s = d["scores"]
    avg = (s["rouge1"] + s["rouge2"] + s["rougeLsum"]) / 3
    rows.append((n.split("_lp")[0], float(n.split("_lp")[1]), s, avg, d.get("mean_gen_words", float("nan"))))
print(f"# Length calibration on validation: {w}\n")
print("| system | length_penalty | R-1 | R-2 | R-Lsum | R-L | BS-F1 | mean(R1,R2,RLsum) | gen words |")
print("|---|---|---|---|---|---|---|---|---|")
for sysn, lp, s, avg, gw in sorted(rows):
    print(f"| {sysn} | {lp:g} | {s['rouge1']:.2f} | {s['rouge2']:.2f} | {s['rougeLsum']:.2f} | {s['rougeL']:.2f} | "
          f"{s.get('bs_f1', float('nan')):.2f} | {avg:.2f} | {gw:.1f} |")
print()
for sysn in sorted({r[0] for r in rows}):
    best = max((r for r in rows if r[0] == sysn), key=lambda r: r[3])
    print(f"best for {sysn}: length_penalty = {best[1]:g} (mean {best[3]:.2f})")
PY
