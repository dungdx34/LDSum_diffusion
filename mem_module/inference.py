import torch
from transformers import AutoTokenizer
from ddpm import DDPMEmbeddingScheduler
from model import DDPMHopfieldLED

@torch.no_grad()
def main():
    ckpt = "ddpm_hopfield_led_ckpt"
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = DDPMHopfieldLED(model_name=ckpt, top_k=8, chunk_size=256)
    model.eval().cuda()

    scheduler = DDPMEmbeddingScheduler(T=200, device="cuda")

    text = "ABC..."
    enc = tok(text, return_tensors="pt", truncation=True, max_length=2048)

    input_ids = enc["input_ids"].cuda()
    attn = enc["attention_mask"].cuda()

    ids = model.generate_summary(input_ids, attn, scheduler, max_len=128)
    summary = tok.batch_decode(ids, skip_special_tokens=True)[0]
    print(summary)

if __name__ == "__main__":
    main()


