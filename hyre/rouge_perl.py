"""
rouge_perl.py — official Perl ROUGE-1.5.5, args "-m -n 2" (+ -a in pyrouge mode), with the text preparation
of the authors' own scripts, in two variants:

  single  one line per summary  (= the old script pyrouge_score_all_multi: lines joined with spaces)
          -> ROUGE-L is computed over the whole summary as ONE sequence  (sentence-level ROUGE-L, "rougeL")
  lines   one sentence per line (= evaluate_rouge.py: </S>, <sent-sep>, line breaks and [.!?]+space split)
          -> ROUGE-L is the union LCS over sentences                    (summary-level ROUGE-L, "rougeLsum")

Common preparation (both variants): <S>, </S>, <sent-sep> removed / used as sentence breaks, lowercase +
PTB bracket remap (clean()), lines containing "here is a summary of the text in vietnamese" dropped from
the PREDICTION only, one reference per document.
No pyrouge and no XML::Parser needed: the files are written in ROUGE's own sentence-per-line format
(-z SPL) and a copy of ROUGE-1.5.5.pl without the (then unused) "use XML::DOM" line is run. This gives the
same numbers as pyrouge (which converts the same lines to SEE html); check with --check_pyrouge in selftest.
Per-document scores come from the -d output, so the system score is their mean (ROUGE-1.5.5 macro average).
"""
import os
import re
import shutil
import tempfile

_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_SENT_TAGS = re.compile(r"</S>|<sent-sep>")
_DROP = ("here is a summary of the text in vietnamese",)
_REMAP = {"-lrb-": "(", "-rrb-": ")", "-lcb-": "{", "-rcb-": "}", "-lsb-": "[", "-rsb-": "]", "``": '"', "''": '"'}
_REMAP_RX = re.compile(r"-lrb-|-rrb-|-lcb-|-rcb-|-lsb-|-rsb-|``|''")
_DETAIL = re.compile(r"^(\S+)\s+ROUGE-(1|2|L)\s+Eval\s+(\d+)\.(\S+)\s+R:([+\-0-9.eE]+)\s+P:([+\-0-9.eE]+)\s+F:([+\-0-9.eE]+)$")


def _clean(t):
    return _REMAP_RX.sub(lambda m: _REMAP[m.group()], t.lower())


def _as_text(v):
    return "\n".join(_as_text(x) for x in v) if isinstance(v, list) else str(v)


def sentences(text, drop_markers):
    text = _as_text(text).replace("\r\n", "\n").replace("\r", "\n")
    text = _clean(_SENT_TAGS.sub("\n", text).replace("<S>", ""))
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or (drop_markers and any(m in line for m in _DROP)):
            continue
        out.extend(p.strip() for p in _SENT_BOUNDARY.split(line) if p.strip())
    return out


def _lines(text, drop_markers, mode):
    s = sentences(text, drop_markers)
    return s if mode == "lines" else [" ".join(s)]



_AVG = re.compile(r"^\S+\s+ROUGE-(1|2|L)\s+Average_F:\s+([0-9.]+)")


def patched_script(rouge_home):
    """ROUGE-1.5.5.pl without 'use XML::DOM' (only needed for the XML config, not for -z SPL)."""
    src = os.path.join(rouge_home, "ROUGE-1.5.5.pl")
    cache = os.environ.get("ROUGE_PATCH_DIR") or os.path.join(tempfile.gettempdir(), f"rouge_nodom_{os.getuid()}")
    os.makedirs(cache, exist_ok=True)
    dst = os.path.join(cache, "ROUGE-1.5.5-nodom.pl")
    txt = open(src, encoding="latin-1").read()
    txt = txt.replace("use XML::DOM;", "# use XML::DOM;  (removed: only the XML config needs it; we use -z SPL)")
    txt = txt.replace("my $parser = new XML::DOM::Parser;", "my $parser;")
    if not os.path.exists(dst) or open(dst, encoding="latin-1").read() != txt:
        open(dst, "w", encoding="latin-1").write(txt)
    return dst


def _write(work, preds, refs, mode):
    sysd, refd = os.path.join(work, "system"), os.path.join(work, "reference")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(sysd); os.makedirs(refd)
    pairs = []
    for i, (p, r) in enumerate(zip(preds, refs)):
        ps, rs = _lines(p, True, mode), _lines(r, False, mode)
        if not rs or not rs[0]:
            raise ValueError(f"empty reference at row {i}")
        pf, rf = os.path.join(sysd, f"summary.{i:09d}.txt"), os.path.join(refd, f"summary.A.{i:09d}.txt")
        with open(pf, "w", encoding="utf-8") as f:
            f.write("\n".join(ps if ps and ps[0] else [""]) + "\n")
        with open(rf, "w", encoding="utf-8") as f:
            f.write("\n".join(rs) + "\n")
        pairs.append((pf, rf))
    return pairs


def score(preds, refs, rouge_home, mode, keep_dir=""):
    """Returns (system_scores dict, per_doc list of dicts) with F1 in [0, 100]."""
    import subprocess
    if os.environ.get("ROUGE_USE_PYROUGE") == "1":
        return score_pyrouge(preds, refs, rouge_home, mode, keep_dir)
    work = keep_dir or tempfile.mkdtemp(prefix=f"rouge_{mode}_")
    pairs = _write(work, preds, refs, mode)
    cfg = os.path.join(work, "files.lst")
    with open(cfg, "w") as f:
        for pf, rf in pairs:
            f.write(f"{pf} {rf}\n")
    cmd = ["perl", patched_script(rouge_home), "-e", os.path.join(rouge_home, "data"),
           "-m", "-n", "2", "-d", "-z", "SPL", cfg]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"ROUGE-1.5.5 failed ({' '.join(cmd)}):\n{res.stderr[-3000:]}")
    raw = res.stdout
    names = {"1": "rouge1", "2": "rouge2", "L": "rougeL"}
    per, tot = {}, {}
    for line in raw.splitlines():
        line = line.strip()
        m = _DETAIL.match(line)
        if m:
            per.setdefault(int(m.group(3)) - 1, {})[names[m.group(2)]] = 100 * float(m.group(7))
            continue
        m = _AVG.match(line)
        if m:
            tot[names[m.group(1)]] = 100 * float(m.group(2))
    if sorted(per) != list(range(len(preds))) or len(tot) != 3:
        raise ValueError("ROUGE output does not cover every document; first lines:\n" + raw[:1500] + res.stderr[-1500:])
    if not keep_dir:
        shutil.rmtree(work, ignore_errors=True)
    return tot, [per[i] for i in range(len(preds))]


def score_pyrouge(preds, refs, rouge_home, mode, keep_dir=""):
    """Original pyrouge route (needs pyrouge + XML::Parser); kept for verification."""
    """Returns (system_scores dict, per_doc list of dicts) with F1 in [0, 100]."""
    from pyrouge import Rouge155
    work = keep_dir or tempfile.mkdtemp(prefix=f"rouge_{mode}_")
    sysd, refd = os.path.join(work, "system"), os.path.join(work, "reference")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(sysd); os.makedirs(refd)
    for i, (p, r) in enumerate(zip(preds, refs)):
        ps, rs = _lines(p, True, mode), _lines(r, False, mode)
        if not rs or not rs[0]:
            raise ValueError(f"empty reference at row {i}")
        with open(os.path.join(sysd, f"summary.{i:09d}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(ps if ps and ps[0] else [""]) + "\n")
        with open(os.path.join(refd, f"summary.A.{i:09d}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(rs) + "\n")
    r = Rouge155(rouge_home)
    r.system_dir, r.model_dir = sysd, refd
    r.system_filename_pattern = r"summary\.(\d+)\.txt"
    r.model_filename_pattern = r"summary\.[A-Z]\.#ID#\.txt"
    args = f"-e {os.path.join(rouge_home, 'data')} -a -m -n 2 -d"
    raw = r.convert_and_evaluate(rouge_args=args)
    tot = r.output_to_dict(raw)
    per = {}
    names = {"1": "rouge1", "2": "rouge2", "L": "rougeL"}
    for line in raw.splitlines():
        m = _DETAIL.match(line.strip())
        if m:
            per.setdefault(int(m.group(3)) - 1, {})[names[m.group(2)]] = 100 * float(m.group(7))
    if sorted(per) != list(range(len(preds))):
        raise ValueError("per-document ROUGE output does not cover every document in order")
    if not keep_dir:
        shutil.rmtree(work, ignore_errors=True)
    system = {"rouge1": 100 * tot["rouge_1_f_score"], "rouge2": 100 * tot["rouge_2_f_score"],
              "rougeL": 100 * tot["rouge_l_f_score"]}
    return system, [per[i] for i in range(len(preds))]
