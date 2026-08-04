import torch
import torch.nn as nn
import torch.nn.functional as F

class HopfieldTopMemory(nn.Module):
    def __init__(self, d_model, d_key=None):
        super().__init__()
        d_key = d_key or d_model
        self.q_proj = nn.Linear(d_model, d_key, bias=False)
        self.k_proj = nn.Linear(d_model, d_key, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    @torch.no_grad()
    def _topk(self, scores, k):
        k = min(k, scores.size(-1))
        vals, idx = torch.topk(scores, k=k, dim=-1)
        return vals, idx

    def forward(self, query, memory_states, top_k=8, attn_mask=None):
        q = self.q_proj(query)
        k = self.k_proj(memory_states)
        v = self.v_proj(memory_states)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (q.size(-1)**0.5)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask[:, None, :] == 0, -1e9)

        topv, topi = self._topk(scores, top_k)

        # v_top = v.gather(dim=1, index=topi.unsqueeze(-1).expand(-1, -1, -1, v.size(-1)))

        B, seq_len, top_k = topi.shape
        topi_expanded = topi.unsqueeze(-1).expand(-1, -1, -1, v.size(-1))
        v_expanded = v.unsqueeze(1).expand(-1, seq_len, -1, -1)
        v_top = torch.gather(v_expanded, dim=2, index=topi_expanded)

        w = F.softmax(topv, dim=-1).unsqueeze(-1)
        read = (w * v_top).sum(dim=-2)

        return self.out(read), topi

    





