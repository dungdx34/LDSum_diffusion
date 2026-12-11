"""
bootstrap.py — paired bootstrap resampling over test documents (Koehn, 2004).

Compares system A and system B on the documents they share (aligned by reference text,
uid, or idx) using the per-document CSVs written by rescore.py.

Example:
  python hyre_scripts/bootstrap.py --a scores/hyre_pubmed.per_doc.csv --b scores/led_pubmed.per_doc.csv \
      --name_a HyRe-DDPM --name_b LED-large --metrics rouge1 rouge2 rougeLsum bs_f1
Output: mean(A), mean(B), mean difference A-B, 95% CI of the difference, two-sided p-value.
"""
import argparse
import csv
import json
import random


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--name_a", default="A"); ap.add_argument("--name_b", default="B")
    ap.add_argument("--align", choices=["refkey", "uid", "idx"], default="refkey")
    ap.add_argument("--metrics", nargs="+", default=["rouge1", "rouge2", "rougeLsum", "rougeL", "bs_f1"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="")
    ap.add_argument("--min_src", type=int, default=0, help="keep documents with src_len >= this (src_len from A)")
    ap.add_argument("--max_src", type=int, default=10**9, help="keep documents with src_len < this")
    a = ap.parse_args()

    A, B = load(a.a), load(a.b)
    ia = {r[a.align]: r for r in A if r.get(a.align)}
    ib = {r[a.align]: r for r in B if r.get(a.align)}
    keys = sorted(set(ia) & set(ib))
    if a.min_src > 0 or a.max_src < 10**9:
        def L(k):
            v = ia[k].get("src_len") or ib[k].get("src_len") or ""
            return int(float(v)) if v != "" else -1
        keys = [k for k in keys if a.min_src <= L(k) < a.max_src]
        print(f"source-length filter [{a.min_src}, {a.max_src}): {len(keys)} documents")
    print(f"aligned {len(keys)} documents (A has {len(A)}, B has {len(B)}) by {a.align}")
    if len(keys) < 0.95 * min(len(A), len(B)) and not (a.min_src > 0 or a.max_src < 10**9):
        print("WARNING: fewer than 95% of documents aligned; check that both systems were scored on the same split")

    rng = random.Random(a.seed)
    res = {"name_a": a.name_a, "name_b": a.name_b, "n_docs": len(keys), "resamples": a.n, "metrics": {}}
    for m in a.metrics:
        if m not in A[0] or m not in B[0]:
            continue
        xa = [float(ia[k][m]) for k in keys]
        xb = [float(ib[k][m]) for k in keys]
        d = [p - q for p, q in zip(xa, xb)]
        obs = sum(d) / len(d)
        boots = []
        for _ in range(a.n):
            s = [d[rng.randrange(len(d))] for _ in range(len(d))]
            boots.append(sum(s) / len(s))
        boots.sort()
        lo, hi = boots[int(0.025 * a.n)], boots[int(0.975 * a.n) - 1]
        # two-sided p: how often the resampled difference has the opposite sign of the observed one
        p = min(1.0, 2 * sum((b <= 0) if obs > 0 else (b >= 0) for b in boots) / a.n)
        res["metrics"][m] = {"mean_a": round(sum(xa) / len(xa), 2), "mean_b": round(sum(xb) / len(xb), 2),
                             "diff": round(obs, 2), "ci95": [round(lo, 2), round(hi, 2)], "p": round(p, 4)}
        print(f"{m:10s} {a.name_a}={res['metrics'][m]['mean_a']:6.2f}  {a.name_b}={res['metrics'][m]['mean_b']:6.2f}  "
              f"diff={obs:+.2f}  95%CI=[{lo:+.2f},{hi:+.2f}]  p={p:.4f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
