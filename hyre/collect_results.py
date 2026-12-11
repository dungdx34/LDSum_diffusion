"""
collect_results.py — gathers every result of the revision runs into one file (RESULTS_SUMMARY.md)
that can be sent back as is: scores with LaTeX rows, run configs, allclose checks, significance,
length buckets, leakage, efficiency.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    O = a.out_dir
    L = ["# HyRe-DDPM revision results\n"]

    L.append("## Scores (same protocol for all systems)\n")
    L.append("| System | n | dup | R-1 | R-2 | R-Lsum | R-L | BS-F1 | gen words | ref words | LaTeX |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    meta_any = None
    for f in sorted(glob.glob(os.path.join(O, "scores", "*.json"))):
        m = json.load(open(f)); s = m["scores"]; meta_any = m
        bs = s.get("bs_f1", float("nan"))
        tex = f"{s['rouge1']:.2f} & {s['rouge2']:.2f} & {s['rougeLsum']:.2f} ({s['rougeL']:.2f}) & {bs:.2f}"
        L.append(f"| {m['name']} | {m['n_docs']} | {m['duplicates_dropped']} | {s['rouge1']:.2f} | {s['rouge2']:.2f} | "
                 f"{s['rougeLsum']:.2f} | {s['rougeL']:.2f} | {bs:.2f} | {m['mean_gen_words']} | {m['mean_ref_words']} | `{tex}` |")
    if meta_any:
        L.append("\nScoring setup: " + json.dumps({k: v for k, v in meta_any.items()
                                                    if k not in ("scores", "name", "n_docs", "duplicates_dropped",
                                                                 "mean_gen_words", "mean_ref_words")}))

    L.append("\n## Inference runs (config.json)\n")
    for f in sorted(glob.glob(os.path.join(O, "outputs", "*", "config.json"))):
        c = json.load(open(f))
        keep = {k: c.get(k) for k in ["n_docs", "n_unique", "seconds_per_doc", "zplan_shape_last_batch",
                                      "mean_src_len", "share_truncated_src", "mean_ref_len_tokens",
                                      "share_refs_hitting_label_cap", "allclose_checks", "pretrained_primer",
                                      "hidden_size_d_model", "params_total", "params_non_backbone",
                                      "train.predict_xstart", "train.noise_schedule", "train.diffusion_steps"]}
        L.append(f"**{os.path.basename(os.path.dirname(f))}**: `{json.dumps(keep, default=str)}`\n")

    L.append("## Significance (paired bootstrap)\n")
    for f in sorted(glob.glob(os.path.join(O, "analysis", "boot_*.json"))):
        b = json.load(open(f))
        L.append(f"**{b['name_a']} vs {b['name_b']}** (n={b['n_docs']}):")
        for m, v in b["metrics"].items():
            L.append(f"- {m}: {v['mean_a']} vs {v['mean_b']}, diff {v['diff']:+.2f}, 95% CI {v['ci95']}, p={v['p']}")
        L.append("")

    for title, pat in [("Results by input length", "length_*.txt"), ("Qualitative examples (selection log)", "examples_*.txt")]:
        L.append(f"## {title}\n")
        for f in sorted(glob.glob(os.path.join(O, "analysis", pat))):
            L.append(f"### {os.path.basename(f)}\n```\n{open(f).read().strip()}\n```\n")

    for title, pat in [("Leakage diagnostic", "leak_*.json"), ("Inference cost", "efficiency_*/efficiency.json")]:
        L.append(f"## {title}\n")
        for f in sorted(glob.glob(os.path.join(O, "analysis", pat))):
            L.append(f"### {f}\n```json\n{open(f).read().strip()}\n```\n")

    path = os.path.join(O, "RESULTS_SUMMARY.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("written", path)


if __name__ == "__main__":
    main()
