import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from accelerate import Accelerator
from dataset import SummDataset, collate_fn
from ddpm import DDPMEmbeddingScheduler
from model import DDPMHopfieldLED

def main():
    accelerator = Accelerator()
    device = accelerator.device

    model_name = "allenai/led-base-16384"
    tok = AutoTokenizer.from_pretrained(model_name)

    texts = ["Long doc"] * 32
    sums = ["shor sum"] * 32

    ds = SummDataset(texts, sums, tok, max_src=2048, max_tgt=128)
    d1 = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=lambda b: collate_fn(b, tok.pad_token_id))

    model = DDPMHopfieldLED(model_name=model_name, top_k=8, chunk_size=256)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    scheduler = DDPMEmbeddingScheduler(T=2000, device=device)

    model, optimizer, df = accelerator.prepare(model, optimizer, d1)

    model.train()
    for epoch in range(1):
        for step, batch in enumerate(d1):
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                labels_attn_mask=batch["labels_attn_mask"],
                scheduler=scheduler,
                lambda_ce=2.0,
            )
            loss = out["loss"]
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if accelerator.is_main_process and step % 20 == 0:
                print(f"step={step} loss={loss.item():.4f} eps={out['loss_eps'].item():.4f} ce={out['loss_ce'].item():.4f}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.unwrap_model(model).led.save_pretrained("ddpm_hopfield_led_ckpt")
        tok.save_pretrained("ddpm_hopfield_led_ckpt")

if __name__ == "__main__":
    main()

