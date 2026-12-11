"""
bertscore_local.py — BERTScore without the bert_score package (only torch + transformers).

Re-implements bert_score 0.3.13 (Zhang et al., 2020) for the setting used in the paper:
idf = False, no baseline rescaling, embeddings of layer `num_layers` (the model is cut after that layer),
slow (python) tokenizer with [CLS]/[SEP], cosine greedy matching in which [CLS]/[SEP] can be matched but get
weight 0, padding similarities set to 0, F = 2PR/(P+R) with NaN -> 0, empty sentence -> P = R = 0,
batches of 64 (the default of BERTScorer.score, which rescore.py used). Checked against bert_score 0.3.13:
identical P/R/F per document (see selftest at the bottom).

  from bertscore_local import score
  P, R, F = score(cands, refs, model_path, num_layers=8)   # torch tensors in [0, 1]
"""
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer

__version__ = "local-reimpl-of-bert_score-0.3.13"


def load(model_path, num_layers, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModel.from_pretrained(model_path)
    model.eval()
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        model.encoder.layer = torch.nn.ModuleList(list(model.encoder.layer)[:num_layers])
    else:
        raise ValueError("only BERT-style encoders (model.encoder.layer) are supported")
    return tok, model.to(device), device


def _encode(tok, s):
    s = s.strip()
    if s == "":
        try:
            return tok.build_inputs_with_special_tokens([])
        except AttributeError:                    # newer transformers: same result for BERT
            return [tok.cls_token_id, tok.sep_token_id]
    return tok.encode(s, add_special_tokens=True, max_length=tok.model_max_length, truncation=True)


@torch.no_grad()
def _embed(model, tok, device, sents, batch_size):
    """Returns {sentence: (embedding [L, d] on cpu, idf weights [L])} for the unique sentences."""
    uniq = sorted(set(sents), key=lambda x: -len(x.split(" ")))
    out = {}
    for i in range(0, len(uniq), batch_size):
        chunk = uniq[i:i + batch_size]
        ids = [torch.tensor(_encode(tok, s), dtype=torch.long) for s in chunk]
        lens = [len(x) for x in ids]
        x = pad_sequence(ids, batch_first=True, padding_value=tok.pad_token_id).to(device)
        mask = torch.zeros_like(x)
        for j, n in enumerate(lens):
            mask[j, :n] = 1
        emb = model(x, attention_mask=mask).last_hidden_state
        for j, s in enumerate(chunk):
            n = lens[j]
            w = torch.ones(n)
            idl = ids[j].tolist()
            for k, t in enumerate(idl):
                if t in (tok.sep_token_id, tok.cls_token_id):
                    w[k] = 0.0
            out[s] = (emb[j, :n].float().cpu(), w)
    return out


def _pad(items, device):
    embs = [e for e, _ in items]
    idfs = [w for _, w in items]
    lens = torch.tensor([len(e) for e in embs])
    E = pad_sequence(embs, batch_first=True, padding_value=2.0)      # bert_score pads embeddings with 2.0
    W = pad_sequence(idfs, batch_first=True, padding_value=0.0)
    M = (torch.arange(E.size(1))[None, :] < lens[:, None]).float()
    return E.to(device), W.to(device), M.to(device)


@torch.no_grad()
def _greedy(ref_e, ref_w, ref_m, hyp_e, hyp_w, hyp_m):
    ref_e = ref_e / ref_e.norm(dim=-1, keepdim=True)
    hyp_e = hyp_e / hyp_e.norm(dim=-1, keepdim=True)
    sim = torch.bmm(hyp_e, ref_e.transpose(1, 2))
    masks = torch.bmm(hyp_m.unsqueeze(2), ref_m.unsqueeze(1)).float()
    sim = sim * masks
    wp = sim.max(dim=2)[0]
    wr = sim.max(dim=1)[0]
    hyp_w = hyp_w / hyp_w.sum(dim=1, keepdim=True)
    ref_w = ref_w / ref_w.sum(dim=1, keepdim=True)
    P = (wp * hyp_w).sum(dim=1)
    R = (wr * ref_w).sum(dim=1)
    F = 2 * P * R / (P + R)
    hyp_zero = hyp_m.sum(dim=1).eq(2)            # only [CLS] [SEP]: empty sentence
    ref_zero = ref_m.sum(dim=1).eq(2)
    P = P.masked_fill(hyp_zero, 0.0).masked_fill(ref_zero, 0.0)
    R = R.masked_fill(hyp_zero, 0.0).masked_fill(ref_zero, 0.0)
    F = F.masked_fill(torch.isnan(F), 0.0)
    return P, R, F


def score(cands, refs, model_path, num_layers=8, batch_size=64, device=None, model_max_length=512):
    tok, model, device = load(model_path, num_layers, device)
    tok.model_max_length = model_max_length
    cands, refs = [str(c) for c in cands], [str(r) for r in refs]
    table = _embed(model, tok, device, cands + refs, batch_size)
    Ps, Rs, Fs = [], [], []
    for i in range(0, len(refs), batch_size):
        r = _pad([table[s] for s in refs[i:i + batch_size]], device)
        h = _pad([table[s] for s in cands[i:i + batch_size]], device)
        P, R, F = _greedy(*r, *h)
        Ps.append(P.cpu()); Rs.append(R.cpu()); Fs.append(F.cpu())
    return torch.cat(Ps), torch.cat(Rs), torch.cat(Fs)


if __name__ == "__main__":
    # selftest against the bert_score package (where it is installed):  python bertscore_local.py <model_path>
    import sys
    mp = sys.argv[1]
    c = ["the cat sat on the mat .", "a dog runs", "a", "memory retrieval helps long documents summarization"]
    r = ["a cat was sitting on the mat", "the dog is running fast", "nothing here", "long document summarization with memory"]
    P, R, F = score(c, r, mp, 8, batch_size=2)
    print("local    ", F.tolist())
    try:
        from bert_score import BERTScorer
        s = BERTScorer(model_type=mp, num_layers=8, batch_size=2)
        s._tokenizer.model_max_length = 512
        P2, R2, F2 = s.score(c, r)
        print("bert_score", F2.tolist())
        print("max diff P/R/F:", (P - P2).abs().max().item(), (R - R2).abs().max().item(), (F - F2).abs().max().item())
    except ImportError:
        print("bert_score not installed: nothing to compare with")
