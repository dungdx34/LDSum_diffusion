"""
length_buckets.py — scores by source-length bucket (Table "Results by Input Length").

src_len comes from the HyRe per-document CSV (written by infer_no_ddim.py -> rescore.py).
Other systems are aligned to it by reference text, so their CSV does not need src_len.
Documents at the 16,384-token limit are truncated, so the last bucket is labelled as such.

Example:
  python hyre_scripts/length_buckets.py --base scores/hyre_govreport.per_doc.csv --base_name HyRe-DDPM \
      --others LED-large=scores/led_govreport.per_doc.csv --metric rouge1
"""
import argparse
import csv

EDGES = [(0, 4096, "<4K"), (4096, 8192, "4K-8K"), (8192, 16384, "8K-16K"), (16384, 10**9, ">=16K (truncated)")]


def load(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--base_name", default="HyRe-DDPM")
    ap.add_argument("--others", nargs="*", default=[], help="NAME=per_doc.csv")
    ap.add_argument("--metric", default="rouge1")
    ap.add_argument("--max_len", type=int, default=16384)
    a = ap.parse_args()

    base = load(a.base)
    if not base or not base[0].get("src_len"):
        raise SystemExit("base CSV has no src_len; score the infer_no_ddim.py outputs with rescore.py")
    systems = {a.base_name: {r["refkey"]: r for r in base}}
    for spec in a.others:
        name, path = spec.split("=", 1)
        systems[name] = {r["refkey"]: r for r in load(path)}

    print(f"metric: {a.metric}")
    header = "| Length | #Docs | " + " | ".join(systems) + " |"
    print(header); print("|" + "---|" * (2 + len(systems)))
    latex = []
    for lo, hi, lab in EDGES:
        if lo == a.max_len:
            docs = [r for r in base if int(r["src_len"]) >= a.max_len]
        else:
            docs = [r for r in base if lo <= int(r["src_len"]) < min(hi, a.max_len)]
        cells = []
        for name, idx in systems.items():
            vals = [float(idx[r["refkey"]][a.metric]) for r in docs if r["refkey"] in idx]
            cells.append(f"{sum(vals) / len(vals):.2f} (n={len(vals)})" if vals else "--")
        print(f"| {lab} | {len(docs)} | " + " | ".join(cells) + " |")
        latex.append(f"{lab} & {len(docs)} & " + " & ".join(c.split(' (')[0] for c in cells) + r" \\")
    print("\nLaTeX rows:\n" + "\n".join(latex))


if __name__ == "__main__":
    main()
