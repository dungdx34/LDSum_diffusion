"""
length_gate.py — length-adaptive memory: use the memory prefix (system A) only for sources of at least
tau tokens, and the plain decoder (system B, same weights without prefix = LED-init for dec_mode frozen)
below tau. tau is chosen on VALIDATION (per-document scores), then applied unchanged to TEST.

  python length_gate.py \
     --valid_a $O/sweep/booksum_v2_frozen/000500_prefix.score.per_doc.csv \
     --valid_b $O/sweep/booksum_v2_frozen/led-init.score.per_doc.csv \
     --test_a $O/outputs/v2frozen_booksum --test_b $O/outputs/led-init_booksum \
     --out $O/outputs/v2gate_booksum
  bash run/02_score.sh new        # scores the gated test outputs like any other run
  python bootstrap.py --a $O/scores/v2gate_booksum.per_doc.csv --b $O/scores/led-init_booksum.per_doc.csv --align idx

Selection criterion (fixed in advance): mean of R-1, R-2 and R-Lsum on validation.
"""
import argparse
import csv
import json
import os

TAUS = [0, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384]
METRICS = ["rouge1", "rouge2", "rougeLsum"]


def load_csv(p):
    with open(p, encoding="utf-8") as f:
        return {r["idx"]: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid_a", required=True); ap.add_argument("--valid_b", required=True)
    ap.add_argument("--test_a", required=True, help="output folder of A on test (outputs.jsonl, config.json)")
    ap.add_argument("--test_b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--taus", type=int, nargs="+", default=TAUS)
    a = ap.parse_args()

    va, vb = load_csv(a.valid_a), load_csv(a.valid_b)
    keys = sorted(set(va) & set(vb))
    srcl = {k: int(float(va[k].get("src_len") or vb[k].get("src_len") or -1)) for k in keys}
    if min(srcl.values()) < 0:
        raise SystemExit("src_len missing in the validation CSVs")
    print(f"validation: {len(keys)} documents")
    print("| tau | docs with memory | R-1 | R-2 | R-Lsum | mean |")
    print("|---|---|---|---|---|---|")
    best = None
    for t in a.taus:
        pick = {k: (va if srcl[k] >= t else vb)[k] for k in keys}
        sc = {m: sum(float(pick[k][m]) for k in keys) / len(keys) for m in METRICS}
        mean = sum(sc.values()) / len(METRICS)
        n_mem = sum(srcl[k] >= t for k in keys)
        print(f"| {t} | {n_mem} | {sc['rouge1']:.2f} | {sc['rouge2']:.2f} | {sc['rougeLsum']:.2f} | {mean:.3f} |")
        if best is None or mean > best[1] + 1e-9:
            best = (t, mean)
    tau = best[0]
    print(f"\nchosen on validation: tau = {tau} tokens")

    A = [json.loads(l) for l in open(os.path.join(a.test_a, "outputs.jsonl"))]
    B = {str(r["idx"]): r for r in (json.loads(l) for l in open(os.path.join(a.test_b, "outputs.jsonl")))}
    os.makedirs(a.out, exist_ok=True)
    n, n_mem = 0, 0
    with open(os.path.join(a.out, "outputs.jsonl"), "w") as f:
        for r in A:
            b = B.get(str(r["idx"]))
            if b is None:
                continue
            use_a = int(r["src_len"]) >= tau
            out = dict(r) if use_a else dict(b, src_len=r["src_len"])
            out["memory_used"] = use_a
            n += 1; n_mem += use_a
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    cfg = json.load(open(os.path.join(a.test_a, "config.json")))
    cfg.update({"n_docs": n, "length_gate": {"tau": tau, "chosen_on": a.valid_a, "test_docs_with_memory": n_mem,
                                              "a": a.test_a, "b": a.test_b}})
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2, default=str)
    print(f"test: {n} documents, memory used for {n_mem} (src_len >= {tau})")


if __name__ == "__main__":
    main()
