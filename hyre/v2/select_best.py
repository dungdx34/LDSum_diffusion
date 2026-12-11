"""select_best.py <sweep_dir> — prints the checkpoint file name with the best validation score.
Criterion (fixed in advance): mean of ROUGE-1, ROUGE-2 and summary-level ROUGE-L. Rows named
<step>_prefix (EMA weights) are candidates; step 000000 (untrained plan) is excluded."""
import glob
import json
import os
import sys

w = sys.argv[1]
pattern = sys.argv[2] if len(sys.argv) > 2 else "ema_0.999_{step}.pt"
best = None
for f in glob.glob(os.path.join(w, "*_prefix.score.json")):
    n = os.path.basename(f)[: -len(".score.json")]
    step = n.split("_")[0]
    if not step.isdigit() or int(step) == 0:
        continue
    s = json.load(open(f))["scores"]
    m = (s["rouge1"] + s["rouge2"] + s["rougeLsum"]) / 3
    if best is None or m > best[0]:
        best = (m, step)
if best is None:
    sys.exit(1)
print(pattern.format(step=best[1]))
