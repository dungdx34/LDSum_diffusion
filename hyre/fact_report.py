"""
fact_report.py — rebuild the faithfulness report from the SAVED scores (scores/fact_<run>_<ds>.json and
.per_doc.csv); runs no model, takes a few minutes. Safe to run while run/21_fact.sh is still scoring (it only
reads finished files; a run still being scored is simply missing).

Per dataset: one table (run, outputs used, n docs, mean summary words, AlignScore, SummaC-ZS), then paired
bootstrap of the main model (A) vs every other run, and the Spearman correlation of AlignScore with summary
length (shorter, more extractive summaries score higher on both metrics).

  python fact_report.py --out_root $OUT --report $OUT/FACT_CLEAN.md
"""
import argparse
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(HERE := os.path.dirname(os.path.abspath(__file__)), "llm"))

ORDER = ["v2frozencleanrp", "v2frozenrp", "base16krp", "ledftcleanrp", "ledftrp", "v2staticrp", "v2gatedcleanrp",
         "v2gatedrp", "qwen3-0.6b", "qwen3-1.7b"]


def words(path):
    n = w = 0
    lens = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            k = len(str(r["gen"]).split())
            lens[str(r["idx"])] = k
            n += 1; w += k
    return w / max(n, 1), lens


_SRC = {}


def novel_bigrams(meta):
    """% of summary bigrams (lower-cased word tokens) absent from the source: abstractiveness; extractive
    copying scores high on AlignScore/SummaC."""
    import llm_data
    p = meta.get("source")
    if not p:
        return float("nan")
    if p not in _SRC:
        _SRC[p] = {str(r["idx"]): r["source"] for r in llm_data.read_raw(p)}
    src = _SRC[p]
    tot = nov = 0
    for line in open(meta["outputs"], encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line); s = src.get(str(r["idx"]))
        if s is None:
            continue
        t = s.lower().split(); sb = set(zip(t, t[1:]))
        g = str(r["gen"]).lower().split(); gb = list(zip(g, g[1:]))
        tot += len(gb); nov += sum(b not in sb for b in gb)
    return 100 * nov / max(tot, 1)


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    c = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    d = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return c / d if d else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--datasets", nargs="+", default=["booksum", "govreport", "arxiv", "pubmed"])
    a = ap.parse_args()
    sc = os.path.join(a.out_root, "scores")
    out = ["# Faithfulness to the full source (AlignScore nli_sp, SummaC-ZS), rebuilt from saved scores\n"]
    for ds in a.datasets:
        runs = {}
        for f in os.listdir(sc):
            if f.startswith("fact_") and f.endswith(f"_{ds}.json"):
                r = f[len("fact_"): -len(f"_{ds}.json")]
                if os.path.exists(os.path.join(sc, f"fact_{r}_{ds}.per_doc.csv")):
                    runs[r] = json.load(open(os.path.join(sc, f)))
        if not runs:
            out.append(f"\n## {ds}\nno scores yet\n"); continue
        names = sorted(runs, key=lambda r: (ORDER.index(r) if r in ORDER else 99, r))
        A = "v2frozencleanrp" if "v2frozencleanrp" in runs else ("v2frozenrp" if "v2frozenrp" in runs else None)
        out.append(f"\n## {ds}  (A = {A})\n\n| run | outputs | n | words | AlignScore | SummaC-ZS | novel 2-grams % | rho(AlignScore, words) |\n|---|---|---|---|---|---|---|---|")
        for r in names:
            m = runs[r]
            try:
                mw, lens = words(m["outputs"])
            except OSError:
                mw, lens = float("nan"), {}
            rows = list(csv.DictReader(open(os.path.join(sc, f"fact_{r}_{ds}.per_doc.csv"), encoding="utf-8")))
            pairs = [(float(x["alignscore"]), lens[x["idx"]]) for x in rows if x["idx"] in lens and x.get("alignscore")]
            rho = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) > 2 else float("nan")
            s = m["scores"]
            try:
                nb = novel_bigrams(m)
            except Exception:  # noqa: BLE001
                nb = float("nan")
            out.append(f"| {r} | {os.path.basename(os.path.dirname(m['outputs']))} | {m['n_docs']} | {mw:.1f} | "
                       f"{s.get('alignscore', float('nan')):.2f} | {s.get('summac_zs', float('nan')):.2f} | {nb:.1f} | {rho:+.2f} |")
        if A:
            for r in names:
                if r == A:
                    continue
                res = subprocess.run([sys.executable, os.path.join(HERE, "bootstrap.py"),
                                      "--a", os.path.join(sc, f"fact_{A}_{ds}.per_doc.csv"),
                                      "--b", os.path.join(sc, f"fact_{r}_{ds}.per_doc.csv"),
                                      "--align", "idx", "--metrics", "alignscore", "summac_zs"],
                                     capture_output=True, text=True)
                out.append(f"\n### {ds}: {A} vs {r}\n```\n{(res.stdout + res.stderr).strip()}\n```")
    open(a.report, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
