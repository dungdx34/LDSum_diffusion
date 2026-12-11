"""sweep_table.py <sweep_dir> — one markdown table of the checkpoint sweep (07_ckpt_sweep.sh)."""
import glob
import json
import os
import sys

w = sys.argv[1]
rows = {}
for f in glob.glob(os.path.join(w, "*.score.json")):
    n = os.path.basename(f)[: -len(".score.json")]
    rows[n] = json.load(open(f))
init = rows.get("led-init", {}).get("scores", {})
keys = ["rouge1", "rouge2", "rougeLsum", "rougeL", "bs_f1"]
print(f"# Checkpoint sweep: {w}\n")
print("| run | n | R-1 | R-2 | R-Lsum | R-L | BS-F1 | dR-1 vs init | gen words |")
print("|---|---|---|---|---|---|---|---|---|")
order = sorted(rows, key=lambda n: (n != "led-init", n.split("_")[0], n))
for n in order:
    s = rows[n]["scores"]
    d = f"{s['rouge1'] - init['rouge1']:+.2f}" if init and n != "led-init" else ""
    print(f"| {n} | {rows[n]['n_docs']} | " + " | ".join(f"{s.get(k, float('nan')):.2f}" for k in keys)
          + f" | {d} | {rows[n].get('mean_gen_words', float('nan')):.1f} |")
steps = sorted({n.split("_")[0] for n in rows if n != "led-init"})
if steps:
    print("\nprefix effect (prefix - noprefix), R-1 / R-2:")
    for st in steps:
        a, b = rows.get(f"{st}_prefix"), rows.get(f"{st}_noprefix")
        if a and b:
            print(f"  {st}: {a['scores']['rouge1'] - b['scores']['rouge1']:+.2f} / "
                  f"{a['scores']['rouge2'] - b['scores']['rouge2']:+.2f}")
