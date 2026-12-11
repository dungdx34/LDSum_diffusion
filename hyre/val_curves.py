"""
val_curves.py — validation curves of the checkpoint selection (R4: "validation curves"): mean of ROUGE-1, ROUGE-2
and ROUGE-Lsum on the fixed validation subset after 500 / 1,000 / 1,500 steps, for HyRe and LED-ft, mean and
range over the training seeds. Reads the sweep folders written by the pipelines ($OUT/sweep/<ds>_pl_<variant>/
<step>_prefix.score.json); no decoding. Writes a PDF figure (one panel per dataset) and a Markdown table.

  python val_curves.py --sweep $OUT/sweep --out $OUT/analysis/val_curves \
      --panel "BookSum|booksum|HyRe=frozen_rp,frozen_seed2_rp,frozen_seed3_rp|LED-ft=ledft_lr1e-5_rp,ledft_lr1e-5_seed2_rp,ledft_lr1e-5_seed3_rp" \
      --panel "arXiv|arxiv|HyRe=frozenclean_rp,frozenclean_seed2_rp,frozenclean_seed3_rp|LED-ft=ledftclean_lr1e-5_rp,ledftclean_lr1e-5_seed2_rp,ledftclean_lr1e-5_seed3_rp"
"""
import argparse
import glob
import json
import os

COLORS = {"HyRe": "#257de0", "LED-ft": "#f47230"}          # validated pair (CVD dE 26.6); identity also by marker + label
MARKERS = {"HyRe": "o", "LED-ft": "s"}


def load(sweep, ds, variant):
    out = {}
    for f in glob.glob(os.path.join(sweep, f"{ds}_pl_{variant}", "*_prefix.score.json")):
        step = os.path.basename(f).split("_")[0]
        if step.isdigit() and int(step) > 0:
            s = json.load(open(f))["scores"]
            out[int(step)] = (s["rouge1"] + s["rouge2"] + s["rougeLsum"]) / 3
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--panel", action="append", required=True, help="Title|dataset|Name=v1,v2|Name=v1,v2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    panels = []
    md = ["| dataset | system | step | mean | min | max | seeds |", "|---|---|---|---|---|---|---|"]
    for spec in a.panel:
        title, ds, *series = spec.split("|")
        data = {}
        for s in series:
            name, vs = s.split("=", 1)
            runs = [load(a.sweep, ds, v) for v in vs.split(",")]
            runs = [r for r in runs if r]
            steps = sorted(set.intersection(*[set(r) for r in runs])) if runs else []
            data[name] = [(t, [r[t] for r in runs]) for t in steps]
            for t, v in data[name]:
                md.append(f"| {title} | {name} | {t} | {sum(v) / len(v):.2f} | {min(v):.2f} | {max(v):.2f} | {len(v)} |")
        panels.append((title, data))
    open(os.path.join(a.out, "VAL_CURVES.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 2.2), squeeze=False)
    for ax, (title, data) in zip(axes[0], panels):
        for name, pts in data.items():
            if not pts:
                continue
            x = [t for t, _ in pts]
            m = [sum(v) / len(v) for _, v in pts]
            lo = [min(v) for _, v in pts]; hi = [max(v) for _, v in pts]
            c = COLORS.get(name, "#444444")
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(x, m, color=c, linewidth=2, marker=MARKERS.get(name, "o"), markersize=5, label=name)
            ax.annotate(name, (x[-1], m[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color="#333333")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("training step")
        ax.set_xticks([500, 1000, 1500])
        ax.set_xlim(400, 1750)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.tick_params(length=2)
    axes[0][0].set_ylabel("val. ROUGE (mean R-1, R-2, R-Lsum)")
    axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    path = os.path.join(a.out, "val_curves.pdf")
    fig.savefig(path, bbox_inches="tight"); fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("figure:", path)


if __name__ == "__main__":
    main()
