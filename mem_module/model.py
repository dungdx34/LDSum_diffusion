import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LEDForConditonalGeneration
from memory import HopfieldTopMemory

class DDPMHopfieldLED(nn.Module):
    def __init__(self, model_name="allenai/led-base-16384", top_k=8, chunk_size=256):
        super().__init__()
        self.led = LEDForConditonalGeneration.from_pretrained(model_name)
        self.d_model = self.led.config.d_model
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.mem = HopfieldTopMemory(d_model=self.d_model)

        self.t_embed = nn.Embedding(2000, self.d_model)
        self.eps_head = nn.Linear(self.d_model, self.d_model)

    def build_chunk_memory(self, enc_hid, enc_mask):
        B, L, D = enc_hid.shape
        cs = self.chunk_size
        M = (L + cs -1) // cs
        pad_len = M * cs - L
        if pad_len > 0:
            enc_hid = torch.cat([enc_hid, enc_hid.new_zeros(B, pad_len, D)], dim=1)
            enc_mask = torch.cat([enc_mask, enc_mask.new_zeros(B, pad_len)], dim=1)
        enc_hid = enc_hid.view(B, M, cs, D)
        enc_mask = enc_mask.view(B, M, cs)

        denom = enc_mask.sum(dim=-1).clamp(min=1).unsqueeze(-1)
        mem = (enc_hid * enc_mask.unsqueeze(-1)).sum(dim=-2) / denom
        mem_mask = (enc_mask.sum(dim=-1)>0).long()
        return mem, mem_mask

    def forward(self, input_ids, attention_mask, labels, labels_attn_mask, scheduler, lambda_ce=1.0):
        B = input_ids.size(0)
        device = input_ids.device

        enc = self.led.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        enc_hid = enc.last_hidden_state

        mem_states, mem_mask = self.build_chunk_memory(enc_hid, attention_mask)

        pad_id = self.led.config.pad_token_id
        labels_for_embed = labels.clone()
        labels_for_embed[labels_for_embed == -100] = pad_id
        x0 = self.led.get_input_embeddings()(labels_for_embed)

        t = scheduler.sample_timesteps(B)
        xt, noise = scheduler.q_sample(x0, t)

        t_emb = self.t_embed(t).unsqueeze(1)
        query = xt + t_emb
        mem_read, _ = self.mem(query, mem_states, top_k=self.top_k, attn_mask=mem_mask)

        dec_inp = xt + mem_read
        out = self.led(
            inputs_embeds=None,
            attention_mask=attention_mask,
            encoder_outputs=enc,
            decoder_inputs_embeds=dec_inp,
            decoder_attention_mask=labels_attn_mask,
            use_cache=False,
            return_dict=True
        )

        h = out.decoder_last_hidden_state

        eps_pred = self.eps_head(h)
        loss_eps = F.mse_loss(eps_pred, noise)

        x0_hat = scheduler.predict_x0_from_eps(xt, t, eps_pred)
        logits = self.led.lm_head(x0_hat)
        loss_ce = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)

        loss = loss_eps + lambda_ce * loss_ce
        return {"loss": loss, "loss_eps": loss_eps.detach(), "loss_ce": loss_ce.detach()}

    @torch.no_grad()
    def generate_summary(self, input_ids, attention_mask, scheduler, max_len=256):
        device = input_ids.device

        enc = self.led.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        mem_states, mem_mask = self.build_chunk_memory(enc.last_hidden_state, attention_mask)

        B = input_ids.size(0)
        D = self.d_model
        xt = torch.rand(B, max_len, D, device=device)

        for t in reversed(range(scheduler.T)):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            query = xt + self.t_embed(t_batch).unsqueeze(1)
            mem_read, _ = self.mem(query, mem_states, top_k=self.top_k, attention_mask=mem_mask)
            dec_inp = xt + mem_read

            out = self.led(
                encoder_outputs=enc,
                attention_mask=attention_mask,
                decoder_inputs_embeds=dec_inp,
                decoder_attention_mask=torch.ones(B, max_len, device=device, dtype=torch.long),
                use_cahe=False,
                return_dict=True
            )

            h = out.decoder_last_hidden_state
            eps_pred = self.eps_head(h)

            xt = scheduler.p_sample_step(xt, t, eps_pred)

        logits = self.led.lm_head(xt)
        ids = torch.argmax(logits, dim=-1)

        return ids

    @torch.no_grad()
    def generate_summary2(
            self,
            input_ids,
            attention_mask,
            scheduler,
            max_new_tokens=512,
            prefix_len=64,  # prefix ngắn (64/128) là đủ, không nên = 512
            num_beams=4,
            no_repeat_ngram_size=3,
            use_global_attention_mask=None,  # optional: pass global_attention_mask if you have it
    ):
        """
        Diffusion -> prefix embeddings, then LED autoregressive generate().

        Args:
          prefix_len: length of diffusion prefix (virtual tokens). Recommend 64/128.
          max_new_tokens: summary length target (512).
        """
        device = input_ids.device

        # 1) Encode source (LED encoder)
        # If you have global_attention_mask, pass it here as well.
        if use_global_attention_mask is not None:
            enc = self.led.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                global_attention_mask=use_global_attention_mask,
                return_dict=True
            )
        else:
            enc = self.led.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )

        enc_hidden = enc.last_hidden_state  # [B, Lsrc, D]

        # 2) Build chunk memory from encoder states
        mem_states, mem_mask = self.build_chunk_memory(enc_hidden, attention_mask)  # [B, M, D], [B, M]

        B = input_ids.size(0)
        D = self.d_model

        # 3) Sample diffusion prefix in embedding space
        # IMPORTANT: DDPM sampling should start from Gaussian noise, not Uniform
        xt = torch.randn(B, prefix_len, D, device=device)

        for t in reversed(range(scheduler.T)):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)

            # query uses xt + timestep embedding
            query = xt + self.t_embed(t_batch).unsqueeze(1)  # [B, prefix_len, D]

            # Hopfield / top-k memory read
            # NOTE: ensure mem() signature matches: (query, mem_states, top_k=..., attn_mask=...)
            mem_read, _ = self.mem(query, mem_states, top_k=self.top_k, attn_mask=mem_mask)  # [B,prefix_len,D]

            dec_inp = xt + mem_read

            # Use LED decoder to produce hidden states for eps prediction
            # We DO NOT decode tokens here, only get hidden for eps_head.
            out = self.led(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_hidden),
                attention_mask=attention_mask,
                decoder_inputs_embeds=dec_inp,
                decoder_attention_mask=torch.ones(B, prefix_len, device=device, dtype=torch.long),
                use_cache=False,
                return_dict=True,
            )

            h = out.decoder_last_hidden_state  # [B, prefix_len, D]
            eps_pred = self.eps_head(h)  # [B, prefix_len, D]

            xt = scheduler.p_sample_step(xt, t, eps_pred)

        # xt is now the sampled prefix embeddings at t=0
        prefix_embeds = xt  # [B, prefix_len, D]

        # 4) Augment encoder hidden states with prefix
        enc_aug = torch.cat([prefix_embeds, enc_hidden], dim=1)  # [B, prefix_len + Lsrc, D]

        # Build augmented attention mask (prefix tokens are valid = 1)
        prefix_mask = torch.ones(B, prefix_len, device=device, dtype=attention_mask.dtype)
        attn_aug = torch.cat([prefix_mask, attention_mask], dim=1)  # [B, prefix_len + Lsrc]

        # 5) Autoregressive generation (this is the key fix!)
        gen_ids = self.led.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_aug),
            attention_mask=attn_aug,
            max_new_tokens=max_new_tokens,  # 512
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=True,
        )

        return gen_ids
























