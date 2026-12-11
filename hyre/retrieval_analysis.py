"""
retrieval_analysis.py — which chunks does the trained top-k read select? (analysis for the paper; no decoding)

For every test document longer than k chunks (shorter documents are read entirely), records the k chunks selected
by HyRe's retrieval and compares them with
  * position:  relative position of the selected chunks (0 = start, 1 = end), in 10 bins, against the share of all
               chunks in each bin;
  * content:   "oracle" chunks = the k chunks with the highest share of reference bigrams; precision@k of the
               retrieval vs. the oracle, against random selection (expected k / N) and the first k chunks (lead-k);
               mean reference-bigram recall of the selected chunks vs. all chunks;
  * sections:  (arXiv/PubMed raw files with section_names/sections) share of selected chunks per section type
               (introduction, related work/background, method, results, conclusion, other) vs. their share of the
               document — approximate: chunk -> sentence by cumulative token counts, sentence -> section by order;
  * faithfulness link (optional --fact_csv): Spearman correlation, over documents, between the per-document
               AlignScore and the share of selected chunks from related-work/background sections.

  python retrieval_analysis.py --ckpt <ema_0.999_XXXX.pt of the main model> --split test \
      --raw $RAW_TEST --out $OUT/analysis/retrieval_arxiv [--fact_csv $OUT/scores/fact_v2frozencleanrp_arxiv.per_doc.csv]
  (run inside the dataset's project folder, like infer_no_ddim.py; --max_docs / --stride for a subset)
"""
import csv
import json
import math
import os
import random
import re
import sys

import torch as th

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm"))
import hyre_common as hc  # noqa: E402
import llm_data  # noqa: E402

WORD = re.compile(r"\w+")
SECTION_TYPES = [
    ("introduction", re.compile(r"intro", re.I)),
    ("related/background", re.compile(r"related|background|previous|prior work|literature|overview|review", re.I)),
    ("method", re.compile(r"method|model|approach|theory|formalism|framework|setup|algorithm|derivation|preliminar", re.I)),
    ("results", re.compile(r"result|experiment|observ|data|simulation|evaluation|analysis|measurement|numerical", re.I)),
    ("conclusion", re.compile(r"conclu|summary|discussion|outlook|remark", re.I)),
]


def sec_type(name):
    for t, rx in SECTION_TYPES:
        if rx.search(name or ""):
            return t
    return "other"


def bigrams(text):
    w = WORD.findall(text.lower())
    return set(zip(w, w[1:]))


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    c = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    d = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return c / d if d else float("nan")


def extra(p):
    p.add_argument("--out", required=True)
    p.add_argument("--raw", required=True, help="raw file of the split (same order as the loader), for references/sections")
    p.add_argument("--fact_csv", default="", help="per-document AlignScore of the same model (factuality.py)")


def section_map(raw_line, tok):
    """Per sentence of article_text: section type, using sections (list of sentence lists) in order."""
    d = json.loads(raw_line)
    names, secs, art = d.get("section_names"), d.get("sections"), d.get("article_text")
    if not (names and secs and art) or len(names) != len(secs):
        return None
    lab = [sec_type(n) for n, s in zip(names, secs) for _ in s]
    if not lab:
        return None
    n = len(art)
    lab = [lab[min(int(i * len(lab) / n), len(lab) - 1)] for i in range(n)] if len(lab) != n else lab   # rescale
    lens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in art]
    return lab, lens


def chunk_sections(lab, lens, n_tok, cs):
    """Section type of every chunk (majority over its tokens), mapping token positions to sentences by cumulative
    sentence lengths, rescaled to the encoded length."""
    total = max(sum(lens), 1)
    cum, c = [], 0
    for L in lens:
        c += L; cum.append(c)
    out = []
    for j in range(math.ceil(n_tok / cs)):
        votes = {}
        for t in range(j * cs, min((j + 1) * cs, n_tok), 32):          # sample every 32nd token
            pos = t / n_tok * total
            k = next((i for i, v in enumerate(cum) if v > pos), len(cum) - 1)
            votes[lab[k]] = votes.get(lab[k], 0) + 1
        out.append(max(votes, key=votes.get) if votes else "other")
    return out


def main():
    ours, args = hc.parse_args(extra)
    os.makedirs(ours.out, exist_ok=True)
    args, model, diffusion, tok, training_args = hc.load_model(ours, args)
    inner, _, _ = hc.parts(model)
    if not hasattr(inner, "plan"):
        raise SystemExit("needs a v2 (HyRe) checkpoint")
    import hyre_v2
    fast = inner.input_transformers
    cs, k = inner.plan.cs, inner.plan.top_k
    raw_lines = [l for l in open(ours.raw, encoding="utf-8") if l.strip()]
    refs = {r["idx"]: r["ref"] for r in llm_data.read_raw(ours.raw)}
    rng = random.Random(0)
    rows = []
    for b in hc.iterate_docs(args, tok, ours):
        ids, am = hyre_v2.repack(b["input_ids"], b["attention_mask"], fast.config.vocab_size, fast.config.pad_token_id)
        with th.no_grad():
            enc = hc.fast_encode(fast, ids, am)
            _, _, idx = inner.compute_prefix(enc, am)
        for i in range(ids.size(0)):
            n_tok = int(am[i].sum()); n_ch = math.ceil(n_tok / cs)
            sel = sorted(set(int(x) for x in idx[i].tolist() if int(x) < n_ch))
            doc = b["idxs"][i]
            ref_bg = bigrams(refs.get(doc, ""))
            row = {"idx": doc, "n_tok": n_tok, "n_chunks": n_ch, "selected": sel}
            if ref_bg:
                rec = []
                for j in range(n_ch):
                    txt = tok.decode(ids[i, j * cs: min((j + 1) * cs, n_tok)].tolist(), skip_special_tokens=True)
                    rec.append(len(ref_bg & bigrams(txt)) / len(ref_bg))
                row["recall"] = rec
                orc = sorted(range(n_ch), key=lambda j: -rec[j])[: min(k, n_ch)]
                row["oracle"] = orc
                row["random"] = rng.sample(range(n_ch), min(k, n_ch))
            sm = section_map(raw_lines[doc], tok) if doc < len(raw_lines) else None
            if sm:
                row["sections"] = chunk_sections(sm[0], sm[1], n_tok, cs)
            rows.append(row)
        if len(rows) % 200 < ids.size(0):
            print(f"{len(rows)} documents", flush=True)
    json.dump(rows, open(os.path.join(ours.out, "retrieval.json"), "w"))

    long_ = [r for r in rows if r["n_chunks"] > k and "oracle" in r]
    rep = [f"# Retrieval analysis ({len(rows)} documents; {len(long_)} longer than k = {k} chunks of {cs} tokens)\n"]
    if long_:
        # position
        sel_bins, all_bins = [0] * 10, [0] * 10
        for r in long_:
            n = r["n_chunks"]
            for j in r["selected"]:
                sel_bins[min(int(10 * (j + 0.5) / n), 9)] += 1
            for j in range(n):
                all_bins[min(int(10 * (j + 0.5) / n), 9)] += 1
        ts, ta = sum(sel_bins), sum(all_bins)
        rep.append("## Position of the selected chunks (share per tenth of the document)\n\n| bin | selected % | all chunks % |\n|---|---|---|")
        for t in range(10):
            rep.append(f"| {t / 10:.1f}-{(t + 1) / 10:.1f} | {100 * sel_bins[t] / ts:.1f} | {100 * all_bins[t] / ta:.1f} |")
        # content
        p = lambda a, b: len(set(a) & set(b)) / len(b)
        prec = sum(p(r["selected"], r["oracle"]) for r in long_) / len(long_)
        prec_rand = sum(p(r["random"], r["oracle"]) for r in long_) / len(long_)
        prec_lead = sum(p(list(range(k)), r["oracle"]) for r in long_) / len(long_)
        rs = sum(sum(r["recall"][j] for j in r["selected"]) / len(r["selected"]) for r in long_) / len(long_)
        ra = sum(sum(r["recall"]) / len(r["recall"]) for r in long_) / len(long_)
        rep.append(f"\n## Overlap with the oracle chunks (top-{k} by reference-bigram recall)\n")
        rep.append(f"precision@{k}: retrieval {100 * prec:.1f}%   random {100 * prec_rand:.1f}%   first {k} chunks {100 * prec_lead:.1f}%")
        rep.append(f"mean reference-bigram recall per chunk: selected {100 * rs:.2f}%   all chunks {100 * ra:.2f}%")
        # sections
        sec = [r for r in long_ if "sections" in r]
        if sec:
            types = [t for t, _ in SECTION_TYPES] + ["other"]
            cs_sel = {t: 0 for t in types}; cs_all = {t: 0 for t in types}
            for r in sec:
                for j in r["selected"]:
                    cs_sel[r["sections"][j]] += 1
                for s in r["sections"]:
                    cs_all[s] += 1
            n1, n2 = sum(cs_sel.values()), sum(cs_all.values())
            rep.append(f"\n## Section of the selected chunks ({len(sec)} documents with section information; approximate)\n\n| section | selected % | all chunks % |\n|---|---|---|")
            for t in types:
                rep.append(f"| {t} | {100 * cs_sel[t] / max(n1, 1):.1f} | {100 * cs_all[t] / max(n2, 1):.1f} |")
            if ours.fact_csv and os.path.exists(ours.fact_csv):
                fa = {int(x["idx"]): float(x["alignscore"]) for x in csv.DictReader(open(ours.fact_csv))}
                xs, ys = [], []
                for r in sec:
                    if r["idx"] in fa:
                        xs.append(sum(r["sections"][j] == "related/background" for j in r["selected"]) / len(r["selected"]))
                        ys.append(fa[r["idx"]])
                if len(xs) > 10:
                    rep.append(f"\nSpearman(share of selected related/background chunks, AlignScore) over {len(xs)} documents: {spearman(xs, ys):+.3f}")
                    hi = [y for x, y in zip(xs, ys) if x > 0]; lo = [y for x, y in zip(xs, ys) if x == 0]
                    if hi and lo:
                        rep.append(f"mean AlignScore: documents with >= 1 selected related/background chunk {sum(hi) / len(hi):.2f} (n={len(hi)}), none {sum(lo) / len(lo):.2f} (n={len(lo)})")
    text = "\n".join(rep) + "\n"
    open(os.path.join(ours.out, "RETRIEVAL.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
