"""
select_examples.py — pick qualitative examples for Table "LED-large vs HyRe-DDPM"
(successes AND failures, as asked by R4/R5), chosen by a fixed rule rather than by hand:
the k documents with the largest ROUGE-1 gain of HyRe over LED and the k with the largest loss.

Optionally adds the continuous-diffusion output (argmax decoding of s1) for the same documents.

Example:
  python hyre_scripts/select_examples.py --hyre outputs/arxiv_alpha0/outputs.jsonl \
      --led led_outputs/arxiv_test.txt --k 2 --min_words 40 --out examples_arxiv.tex
"""
import argparse
import json

from rescore import read_records


def esc(t, n):
    t = " ".join(str(t).split())
    t = t[:n] + (" ..." if len(t) > n else "")
    for a, b in [("\\", " "), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"),
                 ("{", "\\{"), ("}", "\\}"), ("~", " "), ("^", " ")]:
        t = t.replace(a, b)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyre", required=True)
    ap.add_argument("--led", required=True)
    ap.add_argument("--diffusion", default="", help="optional outputs of the continuous diffusion variant")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--min_words", type=int, default=40, help="skip very short references")
    ap.add_argument("--chars", type=int, default=450)
    ap.add_argument("--out", default="examples.tex")
    a = ap.parse_args()

    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    key = lambda r: " ".join(str(r["ref"]).split())[:300].lower()
    H, _ = read_records([a.hyre]); L, _ = read_records([a.led])
    D = {}
    if a.diffusion:
        D = {key(r): r for r in read_records([a.diffusion])[0]}
    lmap = {key(r): r for r in L}
    rows = []
    for h in H:
        k = key(h)
        if k not in lmap or len(str(h["ref"]).split()) < a.min_words:
            continue
        r1h = sc.score(h["ref"], h["gen"])["rouge1"].fmeasure * 100
        r1l = sc.score(h["ref"], lmap[k]["gen"])["rouge1"].fmeasure * 100
        rows.append((r1h - r1l, r1h, r1l, h, lmap[k], D.get(k)))
    rows.sort(key=lambda x: x[0])
    picked = [("Success", x) for x in rows[::-1][: a.k]] + [("Failure", x) for x in rows[: a.k]]

    tex = []
    for lab, (gain, r1h, r1l, h, l, dd) in picked:
        print(f"\n=== {lab}: R-1 HyRe {r1h:.1f} vs LED {r1l:.1f} (gain {gain:+.1f}) uid={h.get('uid')}")
        print("SRC :", " ".join(str(h.get("src_head", "")).split())[:300])
        print("REF :", esc(h["ref"], 400)); print("LED :", esc(l["gen"], 400)); print("HyRe:", esc(h["gen"], 400))
        if dd:
            print("DIFF:", esc(dd["gen"], 200))
        tex.append(f"\\textbf{{{lab}}} (R-1 {r1h:.1f} vs.\\ {r1l:.1f}) & \\textit{{{esc(h['ref'], a.chars)}}} & "
                   f"\\textit{{{esc(l['gen'], a.chars)}}} & \\textit{{{esc(h['gen'], a.chars)}}} \\\\ \\hline")
    open(a.out, "w").write("\n".join(tex) + "\n")
    print(f"\nLaTeX rows for Table tab:qualitative_led written to {a.out}. "
          f"Read every example and describe the failure type (missing content, repetition, factual error).")


if __name__ == "__main__":
    main()
