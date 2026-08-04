from transformers import AutoConfig
from modeling_bart import BartModel
import torch
import torch as th
import torch.nn as nn
from src.modeling.diffusion.nn import (
    SiLU,
    linear,
    timestep_embedding,
)
import math

# from modeling_bart import BartForConditionalGeneration, BartModel
from modeling_longformer import LEDForConditionalGeneration, LEDModel

from mem_module.memory import HopfieldTopMemory
from mem_module.memory_lstm import LSTMMemory, LSTMMemorySimple

class TransformerNetModel_encoder_decoder(nn.Module):
    """
    A transformer model to be used in Diffusion Model Training.

    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes. TODO for the next version
    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        init_pretrained,
        freeze_embeddings,
        use_pretrained_embeddings,
        dropout=0,
        use_checkpoint=False,
        num_heads=1,
        config=None,
        config_name="bert-base-uncased",
        vocab_size=None,
        logits_mode=1,
        encoder_layers = 6,
        decoder_layers = 6,
        top_k=8,
        chunk_size=512,
        load_ckpt=None,
    ):
        super().__init__()

        config_name = "/workspace/storage-shared/nlp/dungdx4/LDSum_diff_v3.2/led-large-16384-arxiv"
        #config_name = "/workspace/storage-shared/nlp/dungdx4/LDSum_diff_v3.2/led-large-16384-pubmed"
        # config_name = "/workspace/led-base-16384"

        if config is None:
            config = AutoConfig.from_pretrained(config_name)
            config.dropout = dropout
            # config.hidden_size = 512

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.use_checkpoint = use_checkpoint
        self.num_heads = num_heads
        self.logits_mode = logits_mode
        self.vocab_size = vocab_size
        self.init_pretrained = init_pretrained
        self.freeze_embeddings = freeze_embeddings
        self.use_pretrained_embeddings = use_pretrained_embeddings
        self.config = config
        self.config_name = config_name
        self.load_ckpt = load_ckpt

        self.embed_scale = 1.0

        self.embedding_dim = 1024
        self.embedding_dim2 = 2048
        config.d_model = 1024

        # self.embedding_dim = 768
        # self.embedding_dim2 = 1536
        # config.d_model = 768

        self.d_model = config.d_model
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.mem = HopfieldTopMemory(d_model=self.d_model)
        self.hidden_dim = config.d_model

        # Option 1: LSTM with attention-based retrieval (more comparable to Hopfield)
        # self.mem = LSTMMemory(
        #     d_model=self.d_model,
        #     num_layers=1,
        #     bidirectional=True,
        #     dropout=0.1
        # )

        # Option 2: Simple LSTM using only final hidden state (pure sequential baseline)
        # self.mem = LSTMMemorySimple(
        #     d_model=self.d_model,
        #     num_layers=1,
        #     bidirectional=True,
        #     dropout=0.1
        # )

        if not self.init_pretrained:
            self.config.encoder_layers = encoder_layers
            self.config.decoder_layers = decoder_layers
            self.config.vocab_size = vocab_size
            self.config.encoder_attention_heads = num_heads
            self.config.decoder_attention_heads = num_heads
            self.config.d_model = in_channels
            self.config.encoder_ffn_dim = model_channels
            self.config.decoder_ffn_dim = model_channels
#             self.embedding_dim = 128 #self.config.d_model // 4
            self.embedding_dim = 2048
            # self.embed_scale = math.sqrt(self.embedding_dim) if self.config.scale_embedding else 1.0
            self.embed_scale = 1

        time_embed_dim = in_channels
        self.time_embed = nn.Sequential(
            linear(in_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, config.d_model),
        )

        self.build_xstart_predictor()
        self.build_input_output_projections()
        self.build_embeddings()

        self.LayerNorm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        if self.load_ckpt is not None:
            self.load_weight(self.load_ckpt)

        # Stage 1: Reasoning module components
        self.reasoning_proj = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        # Optional: More sophisticated reasoning module
        # self.reasoning_proj = nn.Sequential(
        #     nn.Linear(2 * self.hidden_dim, self.hidden_dim),
        #     nn.LayerNorm(self.hidden_dim),
        #     nn.GELU(),
        #     nn.Linear(self.hidden_dim, self.hidden_dim)
        # )

        self.prefix_length = 32  # L_p from your setting

        # Stage 2: Diffusion query projection
        self.query_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        # Or for concatenation version:
        # self.query_proj = nn.Linear(3 * self.hidden_dim, self.hidden_dim)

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

    def get_embeds(self, input_ids):
        return self.input_transformers.led.decoder.embed_tokens(input_ids) * self.embed_scale

    def load_weight(self, path):

        self.load_state_dict(torch.load(path))
        print(f'weigth initialize from {path}')

    def build_xstart_predictor(self):
        # if self.init_pretrained:
        #
        #     temp_bart = BartModel.from_pretrained(self.config_name, config=self.config)
        #     self.input_transformers = temp_bart
        # else:
        #     self.input_transformers = BartModel(self.config, self.embedding_dim)
        
        self.input_transformers = LEDForConditionalGeneration.from_pretrained(self.config_name)
        # self.input_transformers.gradient_checkpointing_disable()

    def build_input_output_projections(self):
        if self.in_channels != self.embedding_dim2:
             # need to adapt the model to the embedding size
            self.input_up_proj_dec = nn.Sequential(
                nn.Linear(self.embedding_dim, self.config.d_model),
#                 nn.Linear(self.embedding_dim * 16, self.config.d_model),
                nn.Tanh(),
                nn.Linear(self.config.d_model, self.config.d_model),
            )
#             print(self.config.d_model)

#             self.input_up_proj_enc = nn.Sequential(
# #                     nn.Linear(self.embedding_dim*8, self.config.d_model),
#                     nn.Linear(int(self.embedding_dim/2), self.config.d_model),
#                     nn.Tanh(),
#                     nn.Linear(self.config.d_model, self.config.d_model),
#                 )

#             self.output_down_proj = nn.Sequential(
#                 nn.Linear(self.config.d_model, self.config.d_model),
#                 nn.Tanh(),
# #                 nn.Linear(self.config.d_model, self.embedding_dim*8),
#                 nn.Linear(self.config.d_model, int(self.embedding_dim/2)),
#             )
        else:
            self.input_up_proj = nn.Identity()
            self.output_down_proj = nn.Identity()


    def build_embeddings(self):

        self.lm_head = nn.Linear(self.embedding_dim, self.input_transformers.led.shared.weight.shape[0], bias=False)

        with th.no_grad():
            self.lm_head.weight = self.input_transformers.led.shared.weight

    def get_logits(self, hidden_repr):
        return self.lm_head(hidden_repr)

    def forward_encoder(self,
                        input_ids=None,
                        timesteps=None,
                        attention_mask=None,
                        decoder_inputs_embeds=None,
                        decoder_attention_mask=None,
                        self_conditions=None,
                        ):
        """
        Forward pass for encoder with reasoning module.

        Stage 1: Reasoning-based retrieval and planning
        - Encodes source document
        - Retrieves relevant memory chunks for reasoning
        - Computes z_plan (reasoning module's prediction of x_0)

        :param input_ids: source document token ids
        :param timesteps: diffusion timestep (used for time embedding)
        :param attention_mask: attention mask for source document
        :param decoder_inputs_embeds: x_t at diffusion timestep t
        :param decoder_attention_mask: attention mask for decoder
        :param self_conditions: self-conditioning signal (if used)
        :return: tuple of (encoder_hidden_states, z_plan)
        """

        # Time embedding for diffusion timestep
        emb = self.time_embed(timestep_embedding(timesteps, self.in_channels))
        seq_length = decoder_inputs_embeds.size(1)
        if len(emb.shape) < 3:
            emb = emb.unsqueeze(1).expand(-1, seq_length, -1)

        # Concatenate self-conditioning if provided
        if self_conditions is not None:
            decoder_inputs_embeds = th.concat((decoder_inputs_embeds, self_conditions), dim=-1)

        # Project decoder inputs (x_t) and add time embedding
        decoder_inputs_embeds = (
                self.input_up_proj_dec(decoder_inputs_embeds)
                + emb
        )
        emb_inputs = self.dropout(self.LayerNorm(decoder_inputs_embeds))

        # ── ENCODE SOURCE DOCUMENT — encoder frozen → no_grad ─────────────
        with th.no_grad():
            enc = self.input_transformers.led.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
        enc_hid = enc.last_hidden_state  # [B, L_source, hidden_dim]

        # ========================================================================
        # BUILD CHUNK-LEVEL MEMORY
        # ========================================================================
        mem_states, mem_mask = self.build_chunk_memory(enc_hid, attention_mask)

        # ========================================================================
        # STAGE 1: REASONING-BASED RETRIEVAL
        # Compute global query for reasoning module
        # ========================================================================
        N_chunks = mem_states.shape[1]
        dynamic_top_k = min(self.top_k, max(2, N_chunks // 2))
            
        q_reason = self.compute_reasoning_query(enc_hid, attention_mask)

        # Retrieve top-k memory chunks for reasoning
        M_k_reason, _ = self.mem(
            q_reason,
            mem_states,
            top_k=dynamic_top_k,
            attn_mask=mem_mask
        )

        # Generate z_plan: reasoning module's direct prediction of x_0
        z_plan = self.reasoning_module(enc_hid, M_k_reason)  # [B, prefix_len, hidden_dim]

        # ========================================================================
        # STAGE 2: DIFFUSION-BASED RETRIEVAL (during denoising)
        # Memory retrieval conditioned on x_t and z_plan
        # ========================================================================
        # Note: During inference, z_plan is computed once and reused
        # Here we compute it for the encoder output, but during p_sample
        # it will be used to guide memory retrieval at each timestep

        mem_read, _ = self.mem(
            emb_inputs,
            mem_states,
            top_k=dynamic_top_k,
            attn_mask=mem_mask
        )

        emb_inputs = emb_inputs + mem_read

        # ========================================================================
        # FULL ENCODER-DECODER FORWARD FOR ENCODER OUTPUTS
        # ========================================================================
        # Encoder frozen → no_grad cho embed_tokens
        with th.no_grad():
            encoder_embed = self.input_transformers.led.encoder.embed_tokens(
                input_ids) * self.embed_scale

        encoder_hidden_states = self.input_transformers(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=encoder_embed,
            decoder_input_ids=None,
            decoder_inputs_embeds=emb_inputs,
            decoder_attention_mask=decoder_attention_mask,
            output_attentions=True,
        ).encoder_last_hidden_state

        return encoder_hidden_states, z_plan

    def forward(self,
                input_ids=None,
                timesteps=None,
                attention_mask=None,
                decoder_inputs_embeds=None,
                decoder_attention_mask=None,
                self_conditions=None,
                hopfield_conditions=None,
                encoder_outputs=None,
                global_attention_mask=None,
                heterograph=None,
                words_positions_source=None,
                sents_positions_source=None,
                ):
        """
        Apply the model to an input batch with two-stage memory retrieval.

        :param decoder_inputs_embeds: x_t at diffusion timestep t
        :param timesteps: diffusion timestep t
        :param input_ids: source document tokens
        :return: predicted noise or x_0
        """
        #assert encoder_outputs is None or input_ids is None

        # Time embedding for diffusion timestep
        emb = self.time_embed(timestep_embedding(timesteps, self.in_channels))
        seq_length = decoder_inputs_embeds.size(1)
        if len(emb.shape) < 3:
            emb = emb.unsqueeze(1).expand(-1, seq_length, -1)

        # Concatenate self-conditioning if provided
        if self_conditions is not None:
            decoder_inputs_embeds = th.concat((decoder_inputs_embeds, self_conditions), dim=-1)

        # Project decoder inputs (x_t) and add time embedding
        decoder_inputs_embeds = (
                self.input_up_proj_dec(decoder_inputs_embeds)
                + emb
        )
        emb_inputs = self.dropout(self.LayerNorm(decoder_inputs_embeds))

        # Encode source document — encoder đã frozen → no_grad tiết kiệm memory
        with th.no_grad():
            enc = self.input_transformers.led.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
        enc_hid = enc.last_hidden_state  # H_x

        # Build chunk-level memory from encoder outputs
        mem_states, mem_mask = self.build_chunk_memory(enc_hid, attention_mask)

        # ========================================================================
        # STAGE 1: REASONING-BASED RETRIEVAL
        # ========================================================================
        # Derive global query from document features for reasoning
        # q_reason: [batch, 1, hidden_dim] - global document representation
        N_chunks = mem_states.shape[1]
        dynamic_top_k = min(self.top_k, max(2, N_chunks // 2))
        
        q_reason = self.compute_reasoning_query(enc_hid, attention_mask)

        # Retrieve top-k memory for reasoning module
        # M_k: [batch, top_k, hidden_dim]
        M_k_reason, _ = self.mem(
            q_reason,
            mem_states,
            top_k=dynamic_top_k,
            attn_mask=mem_mask
        )

        # Reasoning module predicts z_plan (approximates x_0)
        # z_plan: [batch, seq_length, hidden_dim]
        z_plan = self.reasoning_module(enc_hid, M_k_reason)

        # ========================================================================
        # STAGE 2: DIFFUSION-BASED RETRIEVAL
        # ========================================================================
        # Combine x_t, z_plan, and timestep to create query for diffusion retrieval
        # q_t = g(x_t, z_plan, t)
        q_t = self.compute_diffusion_query(emb_inputs, z_plan, emb, hopfield_conditions)

        # Retrieve top-k memory conditioned on both x_t and z_plan
        # M_k^(t): [batch, seq_length, hidden_dim]
        mem_read, _ = self.mem(
            q_t,
            mem_states,
            top_k=dynamic_top_k,
            attn_mask=mem_mask
        )

        # Incorporate retrieved memory into decoder inputs
        emb_inputs = emb_inputs + mem_read

        # ========================================================================
        # TRANSFORMER PROCESSING
        # ========================================================================
        # Encoder frozen → no_grad cho embed_tokens
        encoder_embed = None
        if input_ids is not None:
            with th.no_grad():
                encoder_embed = self.input_transformers.led.encoder.embed_tokens(
                    input_ids) * self.embed_scale

        input_trans_hidden_states = self.input_transformers(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=encoder_embed,
            decoder_input_ids=None,
            decoder_inputs_embeds=emb_inputs,
            decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs,
            global_attention_mask=global_attention_mask,
            heterograph=heterograph,
            words_positions_source=words_positions_source,
            sents_positions_source=sents_positions_source,
        ).last_hidden_state

        h = input_trans_hidden_states

        return h, z_plan  # Return both denoised output and reasoning signal

    def compute_reasoning_query(self, enc_hid, attention_mask):
        """
        Compute global query q_reason from document features.

        Args:
            enc_hid: [batch, source_len, hidden_dim] - encoder hidden states
            attention_mask: [batch, source_len] - attention mask

        Returns:
            q_reason: [batch, 1, hidden_dim] - global document query
        """
        # Option 1: Mean pooling over valid tokens
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(enc_hid.size())
            sum_embeddings = th.sum(enc_hid * mask_expanded, dim=1)
            sum_mask = th.clamp(mask_expanded.sum(dim=1), min=1e-9)
            q_reason = (sum_embeddings / sum_mask).unsqueeze(1)
        else:
            q_reason = enc_hid.mean(dim=1, keepdim=True)

        # Option 2: Learnable projection
        # q_reason = self.global_query_proj(enc_hid.mean(dim=1, keepdim=True))

        return q_reason

    def reasoning_module(self, enc_hid, M_k_reason):
        """
        Reasoning module f_reason that predicts z_plan ≈ x_0.

        Args:
            enc_hid: [batch, source_len, hidden_dim] - encoder hidden states H_x
            M_k_reason: [batch, top_k, hidden_dim] - retrieved memory M_k

        Returns:
            z_plan: [batch, prefix_len, hidden_dim] - planning representation
        """
        # Combine encoder features and retrieved memory
        # Option 1: Concatenate and project
        batch_size = enc_hid.size(0)

        # Global context from mean pooling
        global_context = enc_hid.mean(dim=1)  # [batch, hidden_dim]

        # Memory context from retrieved chunks
        mem_context = M_k_reason.mean(dim=1)  # [batch, hidden_dim]

        # Combine contexts
        combined = th.cat([global_context, mem_context], dim=-1)  # [batch, 2*hidden_dim]

        # Project to planning representation
        z_plan = self.reasoning_proj(combined)  # [batch, hidden_dim]

        # Expand to prefix length
        z_plan = z_plan.unsqueeze(1).expand(-1, self.prefix_length, -1)  # [batch, prefix_len, hidden_dim]

        return z_plan

    def compute_diffusion_query(self, x_t, z_plan, time_emb, self_conditions=None):
        """
        Compute query q_t = g(x_t, z_plan, t) for diffusion-based retrieval.

        Args:
            x_t: [batch, seq_length, hidden_dim] - noisy input at timestep t
            z_plan: [batch, prefix_len, hidden_dim] - reasoning signal
            time_emb: [batch, seq_length, hidden_dim] - time embedding

        Returns:
            q_t: [batch, seq_length, hidden_dim] - query for memory retrieval
        """
        # Option 1: Additive combination
        # Ensure z_plan matches x_t length
        if z_plan.size(1) != x_t.size(1):
            # Interpolate or pad z_plan to match x_t length
            z_plan = self.adapt_plan_length(z_plan, x_t.size(1))

        combined = x_t + z_plan + time_emb
        q_t = self.query_proj(combined)

        # Option 2: Concatenate and project
        # q_t = self.query_proj(th.cat([x_t, z_plan, time_emb], dim=-1))

        return q_t

    def adapt_plan_length(self, z_plan, target_length):
        """
        Adapt z_plan length to match target sequence length.
        """
        if z_plan.size(1) == target_length:
            return z_plan
        elif z_plan.size(1) < target_length:
            # Repeat to match length
            repeats = target_length // z_plan.size(1) + 1
            z_plan = z_plan.repeat(1, repeats, 1)[:, :target_length, :]
        else:
            # Truncate
            z_plan = z_plan[:, :target_length, :]
        return z_plan
