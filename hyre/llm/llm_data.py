"""
llm_data.py — data, prompt and input truncation for the fine-tuned decoder-only LLM baselines (R4: "add fine-tuned
small LLMs (e.g. Qwen3-0.6B/4B)"; R5-3: "all LLM prompts, truncation, decoding ... fully documented").

Everything that defines the protocol is HERE, and every run writes it verbatim into its config.json:

* data: the same raw files as every other system (run/config.sh RAW_TEST / RAW_VALID, train = same folder),
  one document per non-empty line; idx = line number among non-empty lines (= the order the LED/HyRe loaders
  read, so outputs align with them by idx in bootstrap.py)
* source: PubMed/arXiv "article_text" (list of sentences) or Gov-Report/BookSum "source" (string or list),
  sentence tags (<S>, </S>, <sent-sep>) removed, sentences joined with one space
* reference: as export_refs.py ("abstract_text" / "target"), tags removed
* prompt (Qwen3 chat template, thinking disabled, no system message):
      user:      "<INSTRUCTION[dataset]>\n\n<document>"
      assistant: "<summary>"
* truncation: the DOCUMENT is cut to its first MAX_SRC tokens of the LLM's tokenizer (default 16,384 = the LED
  input length); the instruction and the chat template are never cut. Training targets are cut to MAX_TGT tokens.
"""
import json
import re

TAGS = re.compile(r"</?S>|<sent-sep>")

INSTRUCTION = {
    "arxiv": "Write the abstract of the following scientific article.",
    "pubmed": "Write the abstract of the following biomedical research article.",
    "govreport": "Write a summary of the following government report.",
    "booksum": "Write a summary of the following book chapter.",
}
PLACEHOLDER = "@@DOCUMENT@@"


def clean(t):
    if isinstance(t, list):
        t = " ".join(" ".join(x) if isinstance(x, list) else str(x) for x in t)
    return " ".join(TAGS.sub(" ", str(t)).split())


def read_raw(path, src_key="", ref_key=""):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            sk = src_key or next(k for k in ["article_text", "source", "article", "document", "text"] if k in d)
            rk = ref_key or next(k for k in ["abstract_text", "target", "summary", "abstract"] if k in d)
            out.append({"idx": len(out), "source": clean(d[sk]), "ref": clean(d[rk])})
    return out


class PromptBuilder:
    """Token ids of  template(prefix) + document[:max_src] + template(suffix),  built without re-tokenising the
    truncated document (so the cut is exact)."""

    def __init__(self, tok, dataset, max_src=16384):
        self.tok, self.max_src = tok, max_src
        self.instruction = INSTRUCTION[dataset]
        msgs = [{"role": "user", "content": f"{self.instruction}\n\n{PLACEHOLDER}"}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        self.template_text = text
        pre, post = text.split(PLACEHOLDER)
        self.pre = tok(pre, add_special_tokens=False)["input_ids"]
        self.post = tok(post, add_special_tokens=False)["input_ids"]
        self.end = [i for i in [tok.convert_tokens_to_ids("<|im_end|>")] if i is not None and i != tok.unk_token_id] \
            or [tok.eos_token_id]

    def prompt(self, source):
        doc = self.tok(source, add_special_tokens=False)["input_ids"]
        return self.pre + doc[: self.max_src] + self.post, len(doc)

    def target(self, ref, max_tgt):
        return self.tok(ref, add_special_tokens=False)["input_ids"][:max_tgt] + self.end

    def protocol(self):
        return {"instruction": self.instruction, "chat_template_rendered": self.template_text,
                "document_placeholder": PLACEHOLDER, "max_src_tokens": self.max_src,
                "truncation": "document cut to its first max_src_tokens LLM tokens; instruction/template never cut",
                "thinking": "disabled (enable_thinking=False)", "system_message": None,
                "end_of_summary_token_ids": self.end}
