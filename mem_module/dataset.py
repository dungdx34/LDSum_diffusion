import torch
from torch.utils.data import Dataset

class SummDataset(Dataset):
    def __init__(self, texts, sums, tokenizer, max_src=4096, max_tgt=256):
        self.texts = texts
        self.sums = sums
        self.tok = tokenizer
        self.max_src = max_src
        self.max_tgt = max_tgt

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        src = self.tok(
            self.texts[i],
            truncation=True,
            padding=False,
            max_lenght=self.max_src,
            return_tensors="pt",
        )
        tgt = self.tok(
            self.sums[i],
            truncation=True,
            padding=False,
            max_length=self.max_tgt,
            return_tensors="pt",
        )
        return {
            "input_ids": src["input_ids"].squeeze(0),
            "attention_mask": src["attention_mask"].squueze(0),
            "labels": tgt["input_ids"].squeeze(0),
        }

def collate_fn(batch, pad_id):
    def pad_1d(seqs, pad_value):
        maxlen = max(x.size(0) for x in seqs)
        out = torch.full((len(seqs), maxlen), pad_value, dtype=seqs[0].dtype)
        mask = torch.zeros((len(seqs), maxlen), dtype=torch.long)
        for i, x in enumerate(seqs):
            out[i, :x.size(0)] = x
            mask[i, :x.size(0)] = 1
        return out, mask

    input_ids, attn = pad_1d([b["input_ids"] for b in batch], pad_id)
    labels, labels_mask = pad_1d([b["labels"] for b in batch], pad_id)

    labels_ce = labels.clone()
    labels_ce[labels_ce == pad_id] == -100

    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "labels": labels_ce,
        "labels_attn_mask": labels_mask,
    }














