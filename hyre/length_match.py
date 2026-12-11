"""
length_match.py — diagnostic: is system A worse than system B only because its summaries are LONGER?
Cuts every summary of A to the length of B's summary for the SAME document and writes a new outputs.jsonl
(same format), to be scored with rescore.py and compared with bootstrap.py. Not a method, a control:
if length-matched A still loses to B, length does not explain the gap.

  --mode words      first n words of A, n = number of words of B's summary (exact length match)
  --mode sentences  whole leading sentences of A, as many as keep it closest to n words (no cut sentence)

  python length_match.py --a <A outputs.jsonl> --b <B outputs.jsonl> --out <dir> --mode sentences
"""
import argparse
import json
import os
import re

SPLIT = re.compile(r"(?<=[.!?])\s+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["words", "sentences"], default="sentences")
    a = ap.parse_args()
    B = {}
    for l in open(a.b, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); B[int(r["idx"])] = len(str(r["gen"]).split())
    os.makedirs(a.out, exist_ok=True)
    n = la = lb = lo = 0
    with open(os.path.join(a.out, "outputs.jsonl"), "w", encoding="utf-8") as f:
        for l in open(a.a, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            i = int(r["idx"])
            if i not in B:
                continue
            words, target = str(r["gen"]).split(), B[i]
            if a.mode == "words":
                new = words[:target]
            else:
                sents = SPLIT.split(" ".join(words))
                best, cur, acc = [], [], 0
                bestd = abs(0 - target)
                for s in sents:
                    cur.append(s); acc += len(s.split())
                    if abs(acc - target) <= bestd:
                        best, bestd = list(cur), abs(acc - target)
                    if acc >= target:
                        break
                new = " ".join(best).split() or words[:target]
            r["gen_original"] = r["gen"]; r["gen"] = " ".join(new)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1; la += len(words); lb += target; lo += len(new)
    info = {"a": a.a, "b": a.b, "mode": a.mode, "n": n, "mean_words_a_before": la / max(n, 1),
            "mean_words_b": lb / max(n, 1), "mean_words_a_after": lo / max(n, 1)}
    json.dump(info, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
