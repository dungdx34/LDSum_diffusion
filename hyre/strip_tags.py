"""
strip_tags.py — remove the sentence tags of the PubMed/arXiv format (<S>, </S>, <sent-sep>) from GENERATED
summaries, i.e. the same cleaning rescore.py / export_refs.py apply to the references. Writes a copy of
outputs.jsonl (original text kept in "gen_with_tags") + the tag counts.

The v2 models of PubMed/arXiv were trained on abstract_text sentences that still contain <S> ... </S>
(dataloading_mem_infer.py removed <sent-sep> but not these), so they generate them; LED never does (0.1/summary).

  python strip_tags.py --inputs <run>/outputs.jsonl --out <run>_notags
"""
import argparse
import json
import os
import re

TAGS = re.compile(r"<\s*/?\s*S\s*>|<\s*sent-sep\s*>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n = tags = 0
    with open(os.path.join(a.out, "outputs.jsonl"), "w", encoding="utf-8") as f:
        for l in open(a.inputs, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            g = str(r["gen"])
            k = len(TAGS.findall(g))
            r["gen_with_tags"] = g
            r["gen"] = " ".join(TAGS.sub(" ", g).split())
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1; tags += k
    info = {"inputs": a.inputs, "n": n, "tags_removed_per_summary": tags / max(n, 1)}
    cfg = os.path.join(os.path.dirname(a.inputs), "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg)); c["strip_tags"] = info
        json.dump(c, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
