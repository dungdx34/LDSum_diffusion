#!/usr/bin/env bash
# llm_smoke.sh — 5-10 minute check of the LLM baseline code with a REAL model, before the long run:
# loads the model + chat template, fine-tunes 12 optimizer steps on 48 train docs, decodes 8 validation docs,
# scores them. Writes only to $OUT/llm_smoke/<name>_<ds> (no pipeline state files), so it can be deleted.
#
#   GPU=0 MODEL=/path/Qwen3-0.6B NAME=qwen3-0.6b DS=booksum MAX_SRC=4096 bash run/llm_smoke.sh
# MAX_SRC=16384 tests the real input length (more memory); 4096 is enough to test the code path on a busy GPU.
source "$(dirname "$0")/common.sh"
: "${MODEL:?set MODEL=<local model folder>}"
GPU=${GPU:-0}; NAME=${NAME:-smoke}; DS=${DS:-booksum}; MAX_SRC=${MAX_SRC:-4096}
o=$OUT/llm_smoke/${NAME}_$DS
rm -rf "$o"; mkdir -p "$o"
t=${RAW_TEST[$DS]}; tr="$(dirname "$t")/train.${t##*.}"
read -r -a BSA <<< "$(bs_args 2>/dev/null)"
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$S:${PYTHONPATH:-}"
set -e
echo "== train file $tr"; ls -la "$tr"
python -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
echo "== 1/3 fine-tune (48 docs, 12 steps)"
python "$S/llm/llm_sft.py" --model "$MODEL" --dataset "$DS" --train "$tr" --out "$o/sft" --max_train_docs 48 \
  --epochs 1 --micro 1 --accum 4 --n_saves 1 --log_every 4 --max_src "$MAX_SRC" 2>&1 | grep -v "^ \|^{$\|^}$" | tail -n 12
ck=$(ls -d "$o"/sft/checkpoint-* | tail -n 1)
echo "== 2/3 decode 8 validation docs with $ck"
python "$S/llm/llm_infer.py" --model "$ck" --dataset "$DS" --input "${RAW_VALID[$DS]}" --out "$o/val" --max_docs 8 \
  --batch_size 4 --max_src "$MAX_SRC" 2>&1 | tail -n 3
python - "$o/val" <<'PY'
import json, sys
c = json.load(open(sys.argv[1] + "/config.json"))
print("rendered prompt template:\n" + c["protocol"]["chat_template_rendered"])
print("share truncated:", c["share_truncated"], "| s/doc:", round(c["seconds_per_doc"], 2), "| attn:", c["attn_implementation"])
r = json.loads(open(sys.argv[1] + "/outputs.jsonl").readline())
print("example summary:", r["gen"][:400])
PY
echo "== 3/3 score"
python "$S/rescore.py" --inputs "$o/val/outputs.jsonl" --name smoke --out "$o/val.score" "${BSA[@]}" 2>&1 | grep -A8 '"scores"' | head -n 9
echo "== peak GPU memory during the test: see nvidia-smi; smoke test OK"
