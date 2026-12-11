"""
long_util.py — encoding inputs longer than LED's 16,384 positions, for the >20K-token experiments (R4, R5).

LED-large has 16,384 encoder positions. A longer input is cut into windows of `window` tokens; each window
after the first gets its own <s> (with global attention, as LED was fine-tuned) and is encoded independently.
The <s> states of the extra windows are dropped, so the result has one state per input token and the input's
own attention mask. The FIRST window is encoded exactly as a normal 16K input, so a decoder that reads only
the first 16K states sees what plain LED sees; only the memory (plan) reads beyond it.
"""
import torch as th


@th.no_grad()
def encode_windowed(fast, ids, am, window=16384, global_attn=True):
    enc_mod = fast.get_encoder()
    B, L = ids.shape
    bos = fast.config.bos_token_id if fast.config.bos_token_id is not None else 0

    def run(x, m):
        g = None
        if global_attn:
            g = th.zeros_like(x); g[:, 0] = 1
        return enc_mod(input_ids=x, attention_mask=m, global_attention_mask=g, return_dict=True).last_hidden_state

    if L <= window:
        return run(ids, am)
    outs = [run(ids[:, :window], am[:, :window])]
    s = window
    while s < L:
        e = min(L, s + window - 1)
        x = th.cat([ids.new_full((B, 1), bos), ids[:, s:e]], 1)
        m = th.cat([am.new_ones((B, 1)), am[:, s:e]], 1)        # <s> always attended: no fully masked window
        outs.append(run(x, m)[:, 1:])
        s = e
    return th.cat(outs, 1)


def real_lengths(ids, am, vocab):
    return ((am > 0) & (ids < vocab)).sum(1)
