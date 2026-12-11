"""
multiref_stats.py — how many reference summaries does each source document have? (CPU only, no model)

Groups the examples of each split by their source text (whitespace/case-normalised hash) and reports:
  * documents vs. unique sources, distribution of references per source;
  * how different the references of the same source are: mean unigram-F1 and bigram-F1 between pairs of
    references of the same source, against random pairs of references of different sources (floor) and of a
    reference with itself (ceiling = 100);
  * length spread of the references of the same source (coefficient of variation of their word counts).
Writes MULTIREF.md and, per split, groups.json (source hash -> list of example indices) for later evaluation.

  python multiref_stats.py --files booksum:train=$D/train.jsonl booksum:validation=$D/val.jsonl booksum:test=$D/test.jsonl \
      --out $OUT/analysis/multiref
"""
import argparse
import collections
import hashlib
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


def key(text):
    return hashlib.md5(" ".join(text.lower().split()).encode()).hexdigest()


def ngrams(text, n):
    w = WORD.findall(text.lower())
    return collections.Counter(zip(*[w[i:] for i in range(n)]))


def f1(a, b):
    ov = sum((a & b).values())
    if not ov:
        return 0.0
    p, r = ov / max(sum(b.values()), 1), ov / max(sum(a.values()), 1)
    return 200 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="dataset:split=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_pairs", type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(0)
    rep = ["# References per source document\n",
           "| dataset | split | examples | unique sources | sources with >=2 refs | examples in such sources | refs per source (mean / max) |",
           "|---|---|---|---|---|---|---|"]
    sim = ["\n# How different are references of the same source? (F1 x100)\n",
           "| dataset | split | same-source pairs | unigram F1 same source | unigram F1 random pair | bigram F1 same source | bigram F1 random pair | length CV same source |",
           "|---|---|---|---|---|---|---|---|"]
    for spec in a.files:
        name, path = spec.split("=", 1)
        ds, split = name.split(":")
        recs = llm_data.read_raw(path)
        groups = collections.defaultdict(list)
        for r in recs:
            groups[key(r["source"])].append(r["idx"])
        json.dump(groups, open(os.path.join(a.out, f"groups_{ds}_{split}.json"), "w"))
        sizes = [len(v) for v in groups.values()]
        multi = [v for v in groups.values() if len(v) >= 2]
        rep.append(f"| {ds} | {split} | {len(recs)} | {len(groups)} | {len(multi)} | {sum(len(v) for v in multi)} | "
                   f"{st.mean(sizes):.2f} / {max(sizes)} |")
        hist = collections.Counter(sizes)
        rep.append(f"|  |  | refs per source: {', '.join(f'{k}: {hist[k]}' for k in sorted(hist))} |  |  |  |  |")
        if multi:
            by = {r["idx"]: r["ref"] for r in recs}
            pairs = [p for v in multi for p in itertools.combinations(v, 2)]
            rng.shuffle(pairs)
            pairs = pairs[: a.max_pairs]
            allidx = list(by)
            rand = [(rng.choice(allidx), rng.choice(allidx)) for _ in pairs]
            u1 = st.mean(f1(ngrams(by[i], 1), ngrams(by[j], 1)) for i, j in pairs)
            u0 = st.mean(f1(ngrams(by[i], 1), ngrams(by[j], 1)) for i, j in rand)
            b1 = st.mean(f1(ngrams(by[i], 2), ngrams(by[j], 2)) for i, j in pairs)
            b0 = st.mean(f1(ngrams(by[i], 2), ngrams(by[j], 2)) for i, j in rand)
            cv = st.mean(st.pstdev(l) / st.mean(l) for l in ([len(by[i].split()) for i in v] for v in multi) if st.mean(l) > 0)
            sim.append(f"| {ds} | {split} | {len(pairs)} | {u1:.1f} | {u0:.1f} | {b1:.1f} | {b0:.1f} | {cv:.2f} |")
        print(rep[-2], flush=True)
    text = "\n".join(rep + sim) + "\n"
    open(os.path.join(a.out, "MULTIREF.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
