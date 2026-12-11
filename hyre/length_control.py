"""
length_control.py — is a ROUGE/BERTScore gain only an effect of longer summaries?

Cuts every summary of system A to (at most) the number of words of system B's summary for the same document
(aligned by idx), and writes a new output folder that 02_score.sh / rescore.py score like any other run.
If A still beats B after the cut, the gain does not come from A writing more.

  python length_control.py --a $O/outputs/v2frozen_booksum --b $O/outputs/led-init_booksum \
      --out $O/outputs/v2frozen-lencut_booksum
  bash run/02_score.sh new
  python bootstrap.py --a $O/scores/v2frozen-lencut_booksum.per_doc.csv --b $O/scores/led-init_booksum.per_doc.csv --align idx
"""
import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="output folder of the system to cut (outputs.jsonl + config.json)")
    ap.add_argument("--b", required=True, help="output folder of the reference-length system")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = [json.loads(l) for l in open(os.path.join(a.a, "outputs.jsonl"))]
    B = {str(r["idx"]): r for r in (json.loads(l) for l in open(os.path.join(a.b, "outputs.jsonl")))}
    os.makedirs(a.out, exist_ok=True)
    n, cut, wa, wb = 0, 0, 0, 0
    with open(os.path.join(a.out, "outputs.jsonl"), "w") as f:
        for r in A:
            b = B.get(str(r["idx"]))
            if b is None:
                continue
            ga, gb = r["gen"].split(), b["gen"].split()
            if len(ga) > len(gb):
                ga, cut = ga[: len(gb)], cut + 1
            r = dict(r, gen=" ".join(ga))
            wa += len(ga); wb += len(gb); n += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cfg = json.load(open(os.path.join(a.a, "config.json")))
    cfg["length_control"] = {"cut_to": a.b, "n_docs": n, "n_cut": cut}
    cfg["n_docs"] = n
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2, default=str)
    print(f"{n} documents, {cut} cut; mean words after cut: A {wa / max(n, 1):.1f}  B {wb / max(n, 1):.1f}")


if __name__ == "__main__":
    main()
