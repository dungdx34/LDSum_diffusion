"""
fact_matched.py — is the lower AlignScore of system A vs system B explained by A being more abstractive?
Per document: AlignScore of A and B (from factuality.py per_doc.csv) and the share of summary bigrams absent from
the source (novel %). Then
  1) paired regression over documents: dAlign = c + k * dNovel  (d = A - B); c = the AlignScore gap at EQUAL
     novelty, with a bootstrap 95% CI over documents
  2) the gap within quintiles of the mean novelty of the pair
  3) the N documents with the largest gap, both summaries printed (for manual inspection)

  python fact_matched.py --scores $OUT/scores --ds arxiv --a v2frozencleanrp --b ledftcleanrp --show 8
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm"))
import llm_data  # noqa: E402


def novel(src_bigrams, gen):
    g = gen.lower().split(); gb = list(zip(g, g[1:]))
    return 100 * sum(b not in src_bigrams for b in gb) / max(len(gb), 1)


def ols(x, y):
    n = len(x); mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    k = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx if sxx else 0.0
    return my - k * mx, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True); ap.add_argument("--ds", required=True)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--show", type=int, default=8); ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    meta = {r: json.load(open(os.path.join(a.scores, f"fact_{r}_{a.ds}.json"))) for r in (a.a, a.b)}
    src = {str(r["idx"]): r["source"] for r in llm_data.read_raw(meta[a.a]["source"])}
    gen = {r: {str(j["idx"]): str(j["gen"]) for j in map(json.loads, open(meta[r]["outputs"], encoding="utf-8")) if j}
           for r in (a.a, a.b)}
    al = {r: {x["idx"]: float(x["alignscore"]) for x in csv.DictReader(open(os.path.join(a.scores, f"fact_{r}_{a.ds}.per_doc.csv")))}
          for r in (a.a, a.b)}
    keys = [k for k in al[a.a] if k in al[a.b] and k in src and k in gen[a.a] and k in gen[a.b]]
    rows = []
    for k in keys:
        t = src[k].lower().split(); sb = set(zip(t, t[1:]))
        na, nb = novel(sb, gen[a.a][k]), novel(sb, gen[a.b][k])
        rows.append((k, al[a.a][k], al[a.b][k], na, nb))
    dA = [r[1] - r[2] for r in rows]; dN = [r[3] - r[4] for r in rows]
    c, k = ols(dN, dA)
    rng = random.Random(1); bs = []
    for _ in range(a.n_boot):
        s = [rng.randrange(len(rows)) for _ in rows]
        bs.append(ols([dN[i] for i in s], [dA[i] for i in s])[0])
    bs.sort()
    m = lambda v: sum(v) / len(v)
    print(f"## {a.ds}: {a.a} (A) vs {a.b} (B), {len(rows)} documents")
    print(f"AlignScore A={m([r[1] for r in rows]):.2f}  B={m([r[2] for r in rows]):.2f}  raw gap={m(dA):+.2f}")
    print(f"novel bigrams % A={m([r[3] for r in rows]):.1f}  B={m([r[4] for r in rows]):.1f}")
    print(f"slope: {k:+.3f} AlignScore per +1 point of novel-bigram difference")
    print(f"gap at EQUAL novelty (intercept): {c:+.2f}  95%CI=[{bs[int(.025 * len(bs))]:+.2f},{bs[int(.975 * len(bs)) - 1]:+.2f}]")
    print("\ngap within quintiles of the pair's mean novelty:")
    srt = sorted(rows, key=lambda r: (r[3] + r[4]) / 2)
    q = len(srt) // 5
    for i in range(5):
        part = srt[i * q: (i + 1) * q if i < 4 else len(srt)]
        print(f"  Q{i + 1}: novel {m([(r[3] + r[4]) / 2 for r in part]):5.1f}%  A={m([r[1] for r in part]):.2f}  "
              f"B={m([r[2] for r in part]):.2f}  gap={m([r[1] - r[2] for r in part]):+.2f}  (n={len(part)})")
    print(f"\n### {a.show} documents with the largest gap (A lower)")
    for r in sorted(rows, key=lambda r: r[1] - r[2])[: a.show]:
        print(f"\n--- idx {r[0]}: AlignScore A={r[1]:.1f} B={r[2]:.1f}, novel A={r[3]:.1f}% B={r[4]:.1f}%")
        print(f"[A] {' '.join(gen[a.a][r[0]].split())[:1200]}")
        print(f"[B] {' '.join(gen[a.b][r[0]].split())[:1200]}")


if __name__ == "__main__":
    main()
