"""
factuality.py — reference-free faithfulness of summaries to their SOURCE document (R4: "no factuality metric
(e.g. AlignScore, SummaC)"). Same documents, same source text and same settings for every system; writes a
per-document CSV (idx, src_len, alignscore, summac_zs) that bootstrap.py compares with
--metrics alignscore summac_zs --align idx.

Source = the raw document text (llm_data.read_raw: tags removed), cut to its first --max_src_words words
(default 0 = whole document). Summary = the "gen" field of the system's outputs.jsonl, matched by idx.

AlignScore (Zha et al., ACL 2023), evaluation mode nli_sp (the mode of the paper):
  * official package `alignscore` is used if importable (pip wheel + its deps installed offline)
  * otherwise a re-implementation of its inference: the source is split into sentences and grouped into chunks
    of ~350 words, the summary into sentences; every (chunk, sentence) pair is scored by the AlignScore model
    (RoBERTa + 3-way head, probability of ALIGNED), max over chunks, mean over sentences. Weights are read from
    the official checkpoint (AlignScore-large.ckpt); a key mismatch stops the script.
  needs: --align_ckpt AlignScore-large.ckpt  --align_base <local roberta-large folder>
SummaC-ZS (Laban et al., TACL 2022), long-document adaptation: source in blocks of ~--summac_block words of
  whole sentences (sentence-level blocks for 16K-token documents would need ~10^4 NLI calls per summary),
  summary in sentences; score = mean over summary sentences of max over blocks of P(entail) - P(contradict).
  needs: --nli_model <local NLI model folder>, e.g. tals/albert-xlarge-vitaminc-mnli (SummaC's default "vitc");
  entailment/contradiction label ids are read from its config (id2label).

  python factuality.py --outputs <run>/outputs.jsonl --source <raw test file> --out scores/<run>.fact \
      --align_ckpt .../AlignScore-large.ckpt --align_base .../roberta-large --nli_model .../albert-xlarge-vitaminc-mnli \
      --nltk_data $NLTK
"""
import argparse
import csv
import json
import os
import re
import sys

import torch as th

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm"))
import llm_data  # noqa: E402

DEV = th.device("cuda" if th.cuda.is_available() else "cpu")


def make_splitter(nltk_data):
    try:
        import nltk
        if nltk_data:
            nltk.data.path.insert(0, nltk_data)
        nltk.sent_tokenize("A test. Another one.")
        return nltk.sent_tokenize
    except Exception:                                  # noqa: BLE001
        rx = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
        return lambda t: [s for s in rx.split(t) if s.strip()]


def encode_pairs(tok, prem, hyp, max_len):
    """Tokenize (premise, hypothesis) pairs; the hypothesis is first capped at max_len // 2 tokens, so that
    truncating only the premise always fits (a very long summary 'sentence' — no punctuation — otherwise
    makes truncation='only_first' fail: 'Sequence to truncate too short to respect the provided max_length')."""
    ids = tok(list(hyp), add_special_tokens=False, truncation=True, max_length=max_len // 2)["input_ids"]
    hyp = tok.batch_decode(ids, skip_special_tokens=True)
    return tok(list(prem), hyp, truncation="only_first", max_length=max_len, padding=True, return_tensors="pt")


def group(sents, max_words):
    """Consecutive whole sentences, ~max_words words per block."""
    out, cur, n = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and n + w > max_words:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(s); n += w
    if cur:
        out.append(" ".join(cur))
    return out or [""]


# ------------------------------------------------------------------------------------------ AlignScore
class AlignScoreLocal:
    """Inference of AlignScore (nli_sp) with the official checkpoint, without the alignscore package."""

    def __init__(self, ckpt, base, batch_size=32, max_len=512):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(base)
        self.enc = AutoModel.from_pretrained(base, add_pooling_layer=True)
        h = self.enc.config.hidden_size
        self.tri = th.nn.Linear(h, 3)
        sd = th.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
        enc_sd = {k[len("base_model."):]: v for k, v in sd.items() if k.startswith("base_model.")}
        missing, unexpected = self.enc.load_state_dict(enc_sd, strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        if missing or not enc_sd:
            raise SystemExit(f"AlignScore checkpoint does not match {base}: missing {missing[:5]}; checkpoint keys "
                             f"{list(sd)[:8]}")
        if "tri_layer.weight" not in sd:
            raise SystemExit(f"no tri_layer in the AlignScore checkpoint; keys: {[k for k in sd if 'layer' in k][:10]}")
        self.tri.load_state_dict({"weight": sd["tri_layer.weight"], "bias": sd["tri_layer.bias"]})
        self.enc.to(DEV).eval(); self.tri.to(DEV).eval()
        self.bs, self.max_len = batch_size, max_len
        self.info = {"implementation": "re-implementation (nli_sp, chunk 350 words)", "ckpt": ckpt, "base": base,
                     "unused_checkpoint_keys": sorted({k.split(".")[0] for k in sd if not k.startswith(("base_model.", "tri_layer."))})}

    @th.no_grad()
    def pairs(self, prem, hyp):
        out = []
        for i in range(0, len(prem), self.bs):
            b = encode_pairs(self.tok, prem[i: i + self.bs], hyp[i: i + self.bs], self.max_len).to(DEV)
            with th.autocast(DEV.type, dtype=th.bfloat16, enabled=DEV.type == "cuda"):
                pooled = self.enc(**b).pooler_output
            out.append(th.softmax(self.tri(pooled.float()), -1)[:, 0].float().cpu())
        return th.cat(out) if out else th.zeros(0)

    def score(self, src, summ, split):
        # chunking of alignscore/inference.py: n = words // 350 + 1 chunks of len(sentences) // n sentences each
        ps = split(src) or [""]
        per = max(len(ps) // (len(src.split()) // 350 + 1), 1)
        chunks = [" ".join(ps[i: i + per]) for i in range(0, len(ps), per)]
        sents = [s for s in split(summ) if s.strip()] or [summ or "."]
        P = [c for c in chunks for _ in sents]
        H = [s for _ in chunks for s in sents]
        m = self.pairs(P, H).view(len(chunks), len(sents))
        return float(m.max(0).values.mean())


def build_alignscore(a):
    try:
        from alignscore import AlignScore
        sc = AlignScore(model=a.align_base, batch_size=a.batch_size, device=str(DEV), ckpt_path=a.align_ckpt,
                        evaluation_mode="nli_sp", verbose=False)
        return (lambda src, summ, split: float(sc.score(contexts=[src], claims=[summ])[0])), {"implementation": "official alignscore package"}
    except ImportError:
        m = AlignScoreLocal(a.align_ckpt, a.align_base, a.batch_size)
        return m.score, m.info


# ------------------------------------------------------------------------------------------ SummaC-ZS
class SummaCZS:
    def __init__(self, path, block_words=400, batch_size=32, max_len=512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModelForSequenceClassification.from_pretrained(path).to(DEV).eval()
        lab = {v.lower(): int(k) for k, v in self.m.config.id2label.items()}
        find = lambda *names: next((i for n, i in lab.items() if any(x in n for x in names)), None)
        self.ent, self.con = find("entail", "support"), find("contradict", "refute")
        if self.ent is None or self.con is None:
            raise SystemExit(f"cannot find entailment/contradiction labels in {self.m.config.id2label}")
        self.bw, self.bs, self.max_len = block_words, batch_size, max_len
        self.info = {"nli_model": path, "id2label": self.m.config.id2label, "block_words": block_words,
                     "score": "mean over summary sentences of max over source blocks of P(entail) - P(contradict)"}

    @th.no_grad()
    def score(self, src, summ, split):
        blocks = group(split(src), self.bw)
        sents = [s for s in split(summ) if s.strip()] or [summ or "."]
        P = [b for b in blocks for _ in sents]
        H = [s for _ in blocks for s in sents]
        out = []
        for i in range(0, len(P), self.bs):
            b = encode_pairs(self.tok, P[i: i + self.bs], H[i: i + self.bs], self.max_len).to(DEV)
            pr =th.softmax(self.m(**b).logits.float(), -1)
            out.append((pr[:, self.ent] - pr[:, self.con]).cpu())
        m = th.cat(out).view(len(blocks), len(sents))
        return float(m.max(0).values.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True, help="outputs.jsonl of one system")
    ap.add_argument("--source", required=True, help="raw file of the split (same as RAW_TEST)")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json and <out>.per_doc.csv")
    ap.add_argument("--max_src_words", type=int, default=0)
    ap.add_argument("--metrics", nargs="+", default=["alignscore", "summac_zs"])
    ap.add_argument("--align_ckpt", default=""); ap.add_argument("--align_base", default="")
    ap.add_argument("--nli_model", default=""); ap.add_argument("--summac_block", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--nltk_data", default="")
    ap.add_argument("--max_docs", type=int, default=0)
    a = ap.parse_args()
    split = make_splitter(a.nltk_data)
    src = {r["idx"]: r["source"] for r in llm_data.read_raw(a.source)}
    recs = [json.loads(l) for l in open(a.outputs, encoding="utf-8") if l.strip()]
    if a.max_docs:
        recs = recs[: a.max_docs]
    scorers, meta = {}, {"outputs": a.outputs, "source": a.source, "max_src_words": a.max_src_words, "n_docs": len(recs)}
    if "alignscore" in a.metrics:
        if not (a.align_ckpt and a.align_base):
            raise SystemExit("alignscore needs --align_ckpt and --align_base")
        scorers["alignscore"], meta["alignscore"] = build_alignscore(a)
    if "summac_zs" in a.metrics:
        if not a.nli_model:
            raise SystemExit("summac_zs needs --nli_model")
        z = SummaCZS(a.nli_model, a.summac_block, a.batch_size)
        scorers["summac_zs"], meta["summac_zs"] = z.score, z.info
    rows = []
    for n, r in enumerate(recs):
        s = src[int(r["idx"])]
        if a.max_src_words:
            s = " ".join(s.split()[: a.max_src_words])
        g = " ".join(str(r["gen"]).split())
        row = {"uid": r.get("uid", ""), "idx": r["idx"], "src_len": r.get("src_len", "")}
        for k, f in scorers.items():
            row[k] = 100 * f(s, g, split)
        rows.append(row)
        if n % 50 == 0:
            print(f"{n + 1}/{len(recs)} " + " ".join(f"{k}={row[k]:.1f}" for k in scorers), flush=True)
    meta["scores"] = {k: round(sum(r[k] for r in rows) / len(rows), 2) for k in scorers}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(meta, open(a.out + ".json", "w"), indent=2, default=str)
    with open(a.out + ".per_doc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(meta["scores"]))


if __name__ == "__main__":
    main()
