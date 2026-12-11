"""
export_refs.py — writes the raw (untruncated) test references in file order, for rescore.py --raw_refs.

Handles both dataset formats used by the projects:
  * PubMed / arXiv (Cohan et al.):  {"article_text": [...], "abstract_text": ["<S> sent . </S>", ...]}
  * Gov-Report / BookSum processed: {"source": "...", "target": "..."}
Sentence tags (<S>, </S>, <sent-sep>) are removed; list-valued targets are joined with spaces.

Example:
  python hyre_scripts/export_refs.py --input $BASE/LDSum_diff_v3.2/dataset/pubmed-dataset/test.txt \
      --out $OUT/refs/pubmed_test.jsonl
"""
import argparse
import json
import re

TAGS = re.compile(r"</?S>|<sent-sep>")


def clean(t):
    if isinstance(t, list):
        t = " ".join(map(str, t))
    return " ".join(TAGS.sub(" ", str(t)).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="", help="reference field; default: abstract_text, then target, summary")
    a = ap.parse_args()
    n = 0
    with open(a.input, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as g:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            k = a.key or next(k for k in ["abstract_text", "target", "summary", "abstract"] if k in d)
            g.write(json.dumps({"idx": n, "ref": clean(d[k])}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} references ({k}) to {a.out}")


if __name__ == "__main__":
    main()
