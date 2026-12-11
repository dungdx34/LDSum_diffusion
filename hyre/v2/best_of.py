"""best_of.py SWEEPDIR=RESULTDIR [SWEEPDIR=RESULTDIR ...] — best checkpoint over SEVERAL sweeps (e.g. two
learning rates of the same control). Same criterion as select_best.py (mean of R-1, R-2, R-Lsum on the
validation subset; step 0 excluded). Prints the full checkpoint path; the per-sweep best scores go to stderr."""
import glob
import json
import os
import sys

best = None
for pair in sys.argv[1:]:
    w, res = pair.split("=", 1)
    for f in glob.glob(os.path.join(w, "*_prefix.score.json")):
        step = os.path.basename(f).split("_")[0]
        if not step.isdigit() or int(step) == 0:
            continue
        s = json.load(open(f))["scores"]
        m = (s["rouge1"] + s["rouge2"] + s["rougeLsum"]) / 3
        print(f"{w} step {step}: {m:.3f}", file=sys.stderr)
        if best is None or m > best[0]:
            best = (m, os.path.join(res, f"ema_0.999_{step}.pt"))
if best is None:
    sys.exit(1)
print(best[1])
