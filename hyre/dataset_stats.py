"""
dataset_stats.py — statistics for the dataset table of the paper: per split, number of documents, mean and median
source length and mean reference length in LED tokens (and words), share of sources longer than 16,384 tokens.
Same raw files and the same text cleaning as the evaluation (llm_data.read_raw).

  python dataset_stats.py --tokenizer <LED folder> \
      --files arxiv:train=$D/arxiv-dataset/train.txt arxiv:test=$D/arxiv-dataset/test.txt ... \
      [--max_docs 20000]   # subsample very large training splits (first N documents), reported in the table
"""
import argparse
import statistics as st
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm"))
import llm_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--files", nargs="+", required=True, help="dataset:split=path")
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    lines = ["| dataset | split | docs | src tokens mean | src tokens median | src words mean | ref tokens mean | ref words mean | src > 16K |",
             "|---|---|---|---|---|---|---|---|---|"]
    for spec in a.files:
        name, path = spec.split("=", 1)
        ds, split = name.split(":")
        recs = llm_data.read_raw(path)
        n_all = len(recs)
        if a.max_docs and n_all > a.max_docs:
            recs = recs[: a.max_docs]
        sl, rl, sw, rw = [], [], [], []
        for i in range(0, len(recs), a.batch):
            b = recs[i: i + a.batch]
            sl += [len(x) for x in tok([r["source"] for r in b], add_special_tokens=False)["input_ids"]]
            rl += [len(x) for x in tok([r["ref"] for r in b], add_special_tokens=False)["input_ids"]]
            sw += [len(r["source"].split()) for r in b]
            rw += [len(r["ref"].split()) for r in b]
        sub = f" (first {len(recs)} of {n_all})" if len(recs) < n_all else ""
        lines.append(f"| {ds} | {split}{sub} | {n_all} | {st.mean(sl):.0f} | {st.median(sl):.0f} | {st.mean(sw):.0f} | "
                     f"{st.mean(rl):.0f} | {st.mean(rw):.0f} | {100 * sum(x > 16384 for x in sl) / len(sl):.1f}% |")
        print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    if a.out:
        open(a.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
