"""
example_dump.py — qualitative examples for the paper (R5-4: good AND bad outputs, systems side by side).
Picks test documents where system A beats system B most (and least) in ROUGE-1 (per-document scores of
rescore.py), and prints the reference and the outputs of every listed system for the same documents.

  python example_dump.py --out_root $OUT --ds booksum --a v2frozenrp --b ledftrp \
      --show v2frozenrp ledftrp v2gatedrp base16krp --n 3 --max_words 120 --min_src 4096
"""
import argparse
import csv
import json
import os


def outputs(root, run, ds):
    for n in (f"{run}notags_{ds}", f"{run}_{ds}"):
        f = os.path.join(root, "outputs", n, "outputs.jsonl")
        if os.path.exists(f):
            return {str(j["idx"]): j for j in map(json.loads, open(f, encoding="utf-8")) if j}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True); ap.add_argument("--ds", required=True)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--show", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--max_words", type=int, default=120)
    ap.add_argument("--min_src", type=int, default=0)
    a = ap.parse_args()
    sc = lambda r: {x["idx"]: x for x in csv.DictReader(open(os.path.join(a.out_root, "scores", f"{r}_{a.ds}.per_doc.csv")))}
    A, B = sc(a.a), sc(a.b)
    keys = [k for k in A if k in B and float(A[k].get("src_len") or 0) >= a.min_src]
    d = sorted(keys, key=lambda k: float(A[k]["rouge1"]) - float(B[k]["rouge1"]))
    outs = {r: outputs(a.out_root, r, a.ds) for r in a.show}
    cut = lambda t: " ".join(str(t).split()[: a.max_words]) + (" ..." if len(str(t).split()) > a.max_words else "")
    for title, ks in ((f"{a.a} BETTER than {a.b}", d[::-1][: a.n]), (f"{a.a} WORSE than {a.b}", d[: a.n])):
        print(f"\n######## {a.ds}: {title} (ROUGE-1)")
        for k in ks:
            print(f"\n--- idx {k}, src_len {A[k].get('src_len')}, R-1 {a.a}={float(A[k]['rouge1']):.1f} {a.b}={float(B[k]['rouge1']):.1f}")
            ref = next((o[k].get("ref") for o in outs.values() if k in o and o[k].get("ref")), "")
            print(f"[reference] {cut(ref)}")
            for r in a.show:
                if k in outs[r]:
                    print(f"[{r}] {cut(outs[r][k]['gen'])}")


if __name__ == "__main__":
    main()
