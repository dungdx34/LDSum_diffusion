"""
seed_summary.py — training-seed variance (R4: "seeds"). For every system: test scores of each seed, mean and
sample std over seeds. For system A vs every other system B:
  * per-seed difference (A seed i - B seed i), mean +- std over seeds, and how many seeds have A > B
  * paired bootstrap per seed (every A seed vs every B seed, all pairs) -> the WORST p and CI over the pairs
  * paired bootstrap on per-document scores averaged over seeds (variance over documents of the seed-mean)
A system with one run (e.g. LED-init, deterministic) is simply a single "seed".

  python seed_summary.py --scores $OUT/scores --ds arxiv --a ours \
      --sys ours=v2frozencleanrp,v2frozencleanseed2rp,v2frozencleanseed3rp \
      --sys LED-ft=ledftcleanrp,ledftcleanseed2rp,ledftcleanseed3rp --sys LED-init=base16krp
"""
import argparse
import csv
import os
import statistics as st
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ["rouge1", "rouge2", "rougeLsum", "rougeL", "bs_f1"]


def load(p):
    return {r["idx"]: r for r in csv.DictReader(open(p, encoding="utf-8")) if r.get("idx")}


def boot(a_csv, b_csv, metrics):
    out = subprocess.run([sys.executable, os.path.join(HERE, "bootstrap.py"), "--a", a_csv, "--b", b_csv, "--align", "idx",
                          "--metrics", *metrics], capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        p = line.split()
        if p and p[0] in metrics:   # rouge1 A= x B= y diff=+d 95%CI=[lo,hi] p=..
            d = float(line.split("diff=")[1].split()[0]); ci = line.split("95%CI=[")[1].split("]")[0]
            res[p[0]] = (d, ci, float(line.split("p=")[1]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True); ap.add_argument("--ds", required=True)
    ap.add_argument("--sys", action="append", required=True, help="NAME=run1,run2,...")
    ap.add_argument("--a", required=True); ap.add_argument("--metrics", nargs="+", default=METRICS)
    a = ap.parse_args()
    systems = {}
    for s in a.sys:
        name, runs = s.split("=", 1)
        found = [(r, os.path.join(a.scores, f"{r}_{a.ds}.per_doc.csv")) for r in runs.split(",")]
        missing = [r for r, f in found if not os.path.exists(f)]
        if missing:
            print(f"note: {name}: missing {missing} (left out)")
        systems[name] = [(r, f) for r, f in found if os.path.exists(f)]
    systems = {k: v for k, v in systems.items() if v}
    if a.a not in systems:
        raise SystemExit(f"system {a.a} has no scored run")
    data = {k: [load(f) for _, f in v] for k, v in systems.items()}
    common = set.intersection(*[set(d) for runs in data.values() for d in runs])
    print(f"## {a.ds}: {len(common)} test documents scored by every run\n")
    mean = lambda d, m: sum(float(d[i][m]) for i in common) / len(common)
    M = a.metrics
    print("| system | seeds | " + " | ".join(M) + " |\n|---|---|" + "---|" * len(M))
    per = {}
    for k, runs in data.items():
        per[k] = {m: [mean(d, m) for d in runs] for m in M}
        cell = lambda v: f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
        print(f"| {k} | {len(runs)} | " + " | ".join(cell(per[k][m]) for m in M) + " |")
    print("\nper seed:")
    for k, runs in systems.items():
        for j, (r, _) in enumerate(runs):
            print(f"  {k:10s} {r:28s} " + "  ".join(f"{m}={per[k][m][j]:.2f}" for m in M))
    tmp = tempfile.mkdtemp()

    def averaged(k):
        p = os.path.join(tmp, f"{k}.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["idx", "src_len", *M])
            for i in sorted(common, key=lambda x: int(x)):
                w.writerow([i, data[k][0][i].get("src_len", ""), *[st.mean(float(d[i][m]) for d in data[k]) for m in M]])
        return p

    A = a.a
    for B in systems:
        if B == A:
            continue
        print(f"\n### {a.ds}: {A} vs {B}")
        n = min(len(data[A]), len(data[B]))
        if n > 1 and len(data[B]) > 1:
            print(f"per-seed difference (seed i vs seed i, {n} seeds): " + "; ".join(
                f"{m} {st.mean(x):+.2f} ± {st.stdev(x):.2f} ({sum(v > 0 for v in x)}/{n} > 0)"
                for m in M for x in [[per[A][m][j] - per[B][m][j] for j in range(n)]]))
        worst = {}
        for ra, fa in systems[A]:
            for rb, fb in systems[B]:
                for m, (d, ci, p) in boot(fa, fb, M).items():
                    if m not in worst or p > worst[m][2]:
                        worst[m] = (d, ci, p, f"{ra} vs {rb}")
        npairs = len(systems[A]) * len(systems[B])
        print(f"bootstrap of every seed pair ({npairs} pairs), the least significant pair per metric:")
        for m in M:
            if m in worst:
                d, ci, p, w = worst[m]
                print(f"  {m:10s} diff={d:+.2f}  95%CI=[{ci}]  p={p:.4f}   ({w})")
        print("bootstrap of the seed-averaged per-document scores:")
        for m, (d, ci, p) in boot(averaged(A), averaged(B), M).items():
            print(f"  {m:10s} diff={d:+.2f}  95%CI=[{ci}]  p={p:.4f}")


if __name__ == "__main__":
    main()
