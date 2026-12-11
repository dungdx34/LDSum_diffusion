"""
rescore.py — one scoring protocol for EVERY system we ran ourselves.

Reports ROUGE-1/2, sentence-level ROUGE-L (rougeL) and summary-level ROUGE-L (rougeLsum),
and BERTScore P/R/F1, plus a per-document CSV used by bootstrap.py / length_buckets.py.

Input formats (auto-detected per line):
  * jsonl from infer_no_ddim.py / alpha_sweep.py: {"gen":..., "ref":..., "uid":..., "src_len":...}
  * legacy output of inference_main_mem.py (*.txt): ["generated", "reference"]
  * any jsonl with keys (pred|prediction|output|gen) and (ref|reference|target|summary)
Several files (e.g. rank shards) can be given; duplicates (same uid, or same gen+ref) are dropped
and counted.

Rules applied identically to all systems:
  * whitespace normalised (all existing line breaks removed)
  * rougeLsum: sentences split with NLTK punkt (offline: --nltk_data), fallback regex splitter
  * rouge-score with Porter stemming
  * BERTScore F1 exactly as in the authors' original script: BERTScorer(model_type=<local model>,
    num_layers=<layer>), tokenizer max length 512, prediction and reference stripped and truncated to
    510 word pieces of the BERTScore tokenizer (encode -> decode), no IDF, optional rescaling

Example:
  python hyre_scripts/rescore.py --inputs outputs/pubmed_alpha0/outputs.jsonl --name HyRe-PubMed \
      --out scores/hyre_pubmed --nltk_data /path/to/nltk_data \
      --bs_model /path/to/bert-base-uncased --bs_layers 8
Optional: --raw_refs refs.jsonl  (one {"idx":i,"ref":...} or one string per line, in dataset order)
          to score against untruncated references by idx.
"""
import argparse
import csv
import json
import os
import re
import sys


def read_records(paths):
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for n, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, list):
                    recs.append({"gen": obj[0], "ref": obj[1], "idx": n})
                    continue
                g = next((obj[k] for k in ["gen", "pred", "prediction", "output"] if k in obj), None)
                r = next((obj[k] for k in ["ref", "reference", "target", "summary"] if k in obj), None)
                if g is None or r is None:
                    raise ValueError(f"{p}:{n}: cannot find prediction/reference keys in {list(obj)}")
                rec = dict(obj); rec["gen"], rec["ref"] = g, r
                rec.setdefault("idx", n)
                recs.append(rec)
    seen, out, dup = set(), [], 0
    for r in recs:
        key = (r.get("uid"), r.get("idx")) if r.get("uid") else (r["gen"], r["ref"])
        if key in seen:
            dup += 1; continue
        seen.add(key); out.append(r)
    return out, dup


def make_splitter(nltk_data):
    try:
        import nltk
        if nltk_data:
            nltk.data.path.insert(0, nltk_data)
        from nltk.tokenize import sent_tokenize
        sent_tokenize("A test. Another one.")
        return sent_tokenize, "nltk-punkt"
    except Exception as e:
        print("[warn] NLTK punkt/punkt_tab not found (copy nltk_data/tokenizers/punkt_tab to the server and pass --nltk_data); using regex splitter", file=sys.stderr)
        rx = re.compile(r"(?<=[.!?])\s+(?=[A-Za-z0-9(\"'])")
        return (lambda t: [s for s in rx.split(t) if s]), "regex"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, help="prefix for <out>.json and <out>.per_doc.csv")
    ap.add_argument("--raw_refs", default="")
    ap.add_argument("--nltk_data", default="")
    ap.add_argument("--rouge_home", default="", help="ROUGE-1.5.5 folder: use the official Perl ROUGE (as in the paper). "
                    "Empty = Google rouge-score (python) fallback")
    ap.add_argument("--keep_rouge_dir", default="", help="keep the prepared system/reference files here")
    ap.add_argument("--bs_model", default="", help="local path of the BERTScore model; empty = skip BERTScore")
    ap.add_argument("--bs_layers", type=int, default=8, help="BERTScore layer (8 = the setting used for the paper)")
    ap.add_argument("--bs_max_tokens", type=int, default=510, help="truncate candidate and reference to this many word pieces")
    ap.add_argument("--bs_baseline", default="", help="baseline tsv for rescaling (bert_score rescale_baseline/en/<model>.tsv)")
    ap.add_argument("--bs_batch", type=int, default=32)
    a = ap.parse_args()

    recs, dup = read_records(a.inputs)
    if a.raw_refs:
        # replace the (possibly truncated) references decoded from token ids by the raw dataset references,
        # matched by position in the split; check the alignment before trusting it
        raw = [json.loads(l) for l in open(a.raw_refs, encoding="utf-8") if l.strip()]
        raw = {int(r["idx"]): r["ref"] for r in raw}
        # sentence tags (<S> ... </S>, PubMed/arXiv) would otherwise count as the word "s"
        words = lambda t: re.findall(r"[a-z0-9]+", re.sub(r"</?S>|<sent-sep>", " ", str(t)).lower())[:12]
        ok = 0
        for r in recs:
            new = raw.get(int(r["idx"]))
            if new is None:
                continue
            ok += words(new)[:8] == words(r["ref"])[:8]
            r["ref_from_ids"], r["ref"] = r["ref"], new
        rate = ok / max(len(recs), 1)
        print(f"[raw_refs] first-8-word agreement between decoded and raw references: {rate:.1%}")
        if rate < 0.9:
            raise SystemExit("raw references are not aligned with the outputs (loader order differs from the file "
                             "order, or a different split); not using them")
    norm = lambda t: " ".join(str(t).split())
    # alignment key across systems: words of the reference without tags/punctuation/case
    refkey = lambda t: " ".join(re.findall(r"[a-z0-9]+", re.sub(r"</?S>|<sent-sep>", " ", str(t)).lower())[:40])
    rows = [{"uid": r.get("uid", ""), "idx": r.get("idx", ""), "src_len": r.get("src_len", ""), "refkey": refkey(r["ref"])}
            for r in recs]
    meta = {"name": a.name, "n_docs": len(rows), "duplicates_dropped": dup}

    if a.rouge_home:
        import rouge_perl
        preds, refs = [r["gen"] for r in recs], [r["ref"] for r in recs]
        sys1, per1 = rouge_perl.score(preds, refs, a.rouge_home, "single",
                                      os.path.join(a.keep_rouge_dir, "single") if a.keep_rouge_dir else "")
        sys2, per2 = rouge_perl.score(preds, refs, a.rouge_home, "lines",
                                      os.path.join(a.keep_rouge_dir, "lines") if a.keep_rouge_dir else "")
        for row, x, y in zip(rows, per1, per2):
            row.update({"rouge1": x["rouge1"], "rouge2": x["rouge2"], "rougeL": x["rougeL"], "rougeLsum": y["rougeL"],
                        "rouge1_lines": y["rouge1"], "rouge2_lines": y["rouge2"]})
        meta.update({"rouge_backend": "Perl ROUGE-1.5.5 (-z SPL, same numbers as pyrouge), -m -n 2 (Porter stemming)",
                     "rougeL_variant": "one line per summary (old pyrouge_score_all_multi)",
                     "rougeLsum_variant": "one sentence per line (evaluate_rouge.py)",
                     "perl_system_scores_single": sys1, "perl_system_scores_lines": sys2})
    else:
        from rouge_score import rouge_scorer
        import rouge_score
        split, splitter_name = make_splitter(a.nltk_data)
        sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
        for row, r in zip(rows, recs):
            g, ref = norm(r["gen"]), norm(r["ref"])
            sco = sc.score("\n".join(split(ref)), "\n".join(split(g)))
            row.update({k: 100 * sco[k].fmeasure for k in ["rouge1", "rouge2", "rougeL", "rougeLsum"]})
        meta.update({"rouge_backend": f"rouge-score {getattr(rouge_score, '__version__', '?')} (python), stemming",
                     "sentence_splitter": splitter_name})

    if a.bs_model:
        try:
            import bert_score
            from bert_score import BERTScorer
            bs_version = bert_score.__version__
        except ImportError:                       # no bert_score on the server: identical local re-implementation
            import bertscore_local
            BERTScorer, bs_version = None, bertscore_local.__version__
            if a.bs_baseline:
                raise SystemExit("--bs_baseline needs the bert_score package")
        from transformers import AutoTokenizer
        btok = AutoTokenizer.from_pretrained(a.bs_model)

        def trunc(t):
            ids = btok.encode(str(t).strip(), add_special_tokens=False, truncation=True, max_length=a.bs_max_tokens)
            return btok.decode(ids)

        n_trunc_ref = sum(len(btok.encode(str(r["ref"]).strip(), add_special_tokens=False)) > a.bs_max_tokens for r in recs)
        n_trunc_gen = sum(len(btok.encode(str(r["gen"]).strip(), add_special_tokens=False)) > a.bs_max_tokens for r in recs)
        cands = [trunc(r["gen"]) for r in recs]
        refs_t = [trunc(r["ref"]) for r in recs]
        if BERTScorer is not None:
            scorer = BERTScorer(model_type=a.bs_model, num_layers=a.bs_layers, batch_size=a.bs_batch,
                                rescale_with_baseline=bool(a.bs_baseline), baseline_path=a.bs_baseline or None,
                                lang="en" if a.bs_baseline else None)
            scorer._tokenizer.model_max_length = 512
            P, R, F = scorer.score(cands, refs_t)
        else:
            P, R, F = bertscore_local.score(cands, refs_t, a.bs_model, num_layers=a.bs_layers)
        for row, p, rr, f in zip(rows, P.tolist(), R.tolist(), F.tolist()):
            row.update({"bs_p": 100 * p, "bs_r": 100 * rr, "bs_f1": 100 * f})
        meta.update({"bertscore_version": bs_version, "bertscore_model": os.path.basename(a.bs_model.rstrip("/")),
                     "bertscore_layer": a.bs_layers, "bertscore_rescaled": bool(a.bs_baseline), "bertscore_idf": False,
                     "bertscore_max_tokens": a.bs_max_tokens,
                     "share_refs_truncated_for_bertscore": round(n_trunc_ref / len(recs), 4),
                     "share_gens_truncated_for_bertscore": round(n_trunc_gen / len(recs), 4)})

    keys = [k for k in ["rouge1", "rouge2", "rougeL", "rougeLsum", "rouge1_lines", "rouge2_lines", "bs_p", "bs_r", "bs_f1"]
            if k in rows[0]]
    meta["scores"] = {k: round(sum(r[k] for r in rows) / len(rows), 2) for k in keys}
    meta["mean_gen_words"] = round(sum(len(norm(r["gen"]).split()) for r in recs) / len(recs), 1)
    meta["mean_ref_words"] = round(sum(len(norm(r["ref"]).split()) for r in recs) / len(recs), 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(meta, open(a.out + ".json", "w"), indent=2)
    with open(a.out + ".per_doc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(meta, indent=2))
    s = meta["scores"]
    print(f"\nLaTeX row: {s['rouge1']:.2f} & {s['rouge2']:.2f} & {s['rougeLsum']:.2f} ({s['rougeL']:.2f}) & "
          f"{s.get('bs_f1', float('nan')):.2f}")


if __name__ == "__main__":
    main()
