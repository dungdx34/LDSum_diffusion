"""
multiref_eval.py — does a stochastic plan capture the variation between the references of the same document?
(BookSum chapters have several reference summaries; groups from multiref_stats.py.) CPU only.

Inputs (outputs.jsonl files of infer_no_ddim.py, records with "idx" and "gen"):
  --det        deterministic outputs (e.g. the stochastic model with latent 0, or a deterministic HyRe)
  --samples    outputs of the same model with different prior-sampling seeds (>= 2 files)
  --post       outputs decoded with the posterior latent of each example's own reference (oracle), optional
Only documents with >= 2 references are used. ROUGE-1/2 F1 here are our own implementation (lower-cased word
tokens, no stemming), used only for these relative comparisons.

Reports
  (1) reference-specific information (oracle): ROUGE of the posterior-decoded summary of example e against e's own
      reference minus against the other references of the same chapter. 0 = the latent carries nothing specific.
      The same "own minus other" for the references themselves is undefined; for deterministic outputs it is 0 on
      average by symmetry, so it is reported as a check.
  (2) diversity of prior samples: share of chapters whose samples are identical; mean pairwise ROUGE-2 F1 between
      samples (100 = identical).
  (3) coverage of the references: for each reference, the best ROUGE among the N samples (best-of-N), the mean over
      samples, and the deterministic output; best-of-N > deterministic means the samples spread toward
      different references rather than only adding noise.
  python multiref_eval.py --groups groups_booksum_test.json --raw $RAW_TEST --det A/outputs.jsonl \
      --samples S0/outputs.jsonl S1/outputs.jsonl S2/outputs.jsonl S3/outputs.jsonl --post P/outputs.jsonl --out DIR
"""
import argparse
import collections
import itertools
import json
import os
import random
import re
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm"))
import llm_data  # noqa: E402

WORD = re.compile(r"\w+")


def grams(t, n):
    w = WORD.findall(t.lower())
    return collections.Counter(zip(*[w[i:] for i in range(n)]))


def rf(a, b, n):
    A, B = grams(a, n), grams(b, n)
    ov = sum((A & B).values())
    if not ov:
        return 0.0
    p, r = ov / sum(A.values()), ov / sum(B.values())
    return 200 * p * r / (p + r)


def load(path):
    return {int(json.loads(l)["idx"]): json.loads(l)["gen"] for l in open(path, encoding="utf-8") if l.strip()}


def boot(x, n=1000, seed=0):
    rng = random.Random(seed)
    m = sum(x) / len(x)
    bs = sorted(sum(x[rng.randrange(len(x))] for _ in x) / len(x) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--post", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    refs = {r["idx"]: r["ref"] for r in llm_data.read_raw(a.raw)}
    groups = [sorted(v) for v in json.load(open(a.groups)).values() if len(v) >= 2]
    det, smp = load(a.det), [load(p) for p in a.samples]
    post = load(a.post) if a.post else None
    L = [f"# Multi-reference evaluation {a.label}\n", f"{len(groups)} chapters with >= 2 references, "
         f"{sum(len(g) for g in groups)} references; {len(smp)} prior samples per chapter. ROUGE F1 x100 (own implementation).\n"]

    # (1) oracle: reference-specific information in the posterior latent
    if post:
        rows = {1: [], 2: []}
        for g in groups:
            for e in g:
                if e not in post:
                    continue
                for n in (1, 2):
                    own = rf(post[e], refs[e], n)
                    oth = st.mean(rf(post[e], refs[o], n) for o in g if o != e)
                    rows[n].append(own - oth)
        L.append("## (1) Posterior (oracle) latent: ROUGE against the own reference minus against the other references of the chapter\n")
        for n in (1, 2):
            m, lo, hi = boot(rows[n])
            L.append(f"ROUGE-{n}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  ({len(rows[n])} references)")
        # same quantity for the deterministic output, by reference: check (should be ~0)
        chk = []
        for g in groups:
            rep_e = g[0]
            if rep_e not in det:
                continue
            for e in g:
                chk.append(rf(det[rep_e], refs[e], 2) - st.mean(rf(det[rep_e], refs[o], 2) for o in g if o != e))
        L.append(f"check, deterministic output: ROUGE-2 own minus other {st.mean(chk):+.2f} (0 by symmetry)\n")

    # (2) diversity of prior samples (one output per chapter: first example of the group)
    ident, pr2 = 0, []
    for g in groups:
        e = g[0]
        outs = [s[e] for s in smp if e in s]
        if len(outs) < 2:
            continue
        ident += all(o == outs[0] for o in outs)
        pr2.append(st.mean(rf(x, y, 2) for x, y in itertools.combinations(outs, 2)))
    L.append("## (2) Diversity of prior samples\n")
    L.append(f"chapters with identical samples: {ident}/{len(pr2)} ({100 * ident / max(len(pr2), 1):.1f}%); "
             f"mean pairwise ROUGE-2 between samples: {st.mean(pr2):.1f}")
    rr = []
    for g in groups:
        rr.append(st.mean(rf(refs[x], refs[y], 2) for x, y in itertools.combinations(g, 2)))
    L.append(f"for comparison, mean pairwise ROUGE-2 between the references of a chapter: {st.mean(rr):.1f}\n")

    # (3) coverage of the references
    best = {1: [], 2: []}; mean_s = {1: [], 2: []}; dets = {1: [], 2: []}
    diff_best = {1: [], 2: []}
    for g in groups:
        e0 = g[0]
        outs = [s[e0] for s in smp if e0 in s]
        if not outs or e0 not in det:
            continue
        for e in g:
            for n in (1, 2):
                sc = [rf(o, refs[e], n) for o in outs]
                d = rf(det[e0], refs[e], n)
                best[n].append(max(sc)); mean_s[n].append(st.mean(sc)); dets[n].append(d)
                diff_best[n].append(max(sc) - d)
    L.append("## (3) Coverage of the references (per reference; summaries generated once per chapter)\n")
    L.append("| | deterministic | prior sample (mean) | best of N samples | best-of-N minus deterministic [95% CI] |")
    L.append("|---|---|---|---|---|")
    for n in (1, 2):
        m, lo, hi = boot(diff_best[n])
        L.append(f"| ROUGE-{n} | {st.mean(dets[n]):.2f} | {st.mean(mean_s[n]):.2f} | {st.mean(best[n]):.2f} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    text = "\n".join(L) + "\n"
    open(os.path.join(a.out, "MULTIREF_EVAL.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
