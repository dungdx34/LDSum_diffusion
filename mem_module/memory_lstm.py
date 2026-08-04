import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMMemory(nn.Module):
    """
    Sequential LSTM-based memory for document encoding.
    Compresses chunk-level representations into a sequential hidden state.
    """

    def __init__(self, d_model, num_layers=1, bidirectional=True, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.hidden_dim = d_model // 2 if bidirectional else d_model

        # LSTM for processing memory chunks sequentially
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=self.hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Attention mechanism for retrieval
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)

    def forward(self, query, memory, top_k=None, attn_mask=None):
        """
        Retrieve from LSTM-processed memory.

        Args:
            query: [B, seq_len, d_model] or [B, 1, d_model] - query representations
            memory: [B, num_chunks, d_model] - chunk-level memory (keys and values)
            top_k: int - number of chunks to retrieve (if None, use all)
            attn_mask: [B, num_chunks] - mask for valid memory chunks

        Returns:
            retrieved: [B, seq_len, d_model] - retrieved memory
            attn_weights: [B, seq_len, num_chunks] or [B, seq_len, top_k] - attention weights
        """
        B, num_chunks, d_model = memory.size()
        seq_len = query.size(1)

        # ========================================================================
        # STEP 1: Process memory chunks sequentially with LSTM
        # ========================================================================
        # LSTM expects: [B, seq_len, input_size]
        lstm_out, (h_n, c_n) = self.lstm(memory)  # [B, num_chunks, d_model]

        # lstm_out contains the hidden states at each timestep
        # This compresses information sequentially
        processed_memory = lstm_out  # [B, num_chunks, d_model]

        # ========================================================================
        # STEP 2: Attention-based retrieval from processed memory
        # ========================================================================
        # Project query, keys, and values
        Q = self.query_proj(query)  # [B, seq_len, d_model]
        K = self.key_proj(processed_memory)  # [B, num_chunks, d_model]
        V = self.value_proj(processed_memory)  # [B, num_chunks, d_model]

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_model ** 0.5)  # [B, seq_len, num_chunks]

        # Apply attention mask if provided
        if attn_mask is not None:
            # attn_mask: [B, num_chunks] -> [B, 1, num_chunks]
            attn_mask = attn_mask.unsqueeze(1)
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))

        # ========================================================================
        # STEP 3: Top-k retrieval (sparse)
        # ========================================================================
        if top_k is not None and top_k < num_chunks:
            # Get top-k scores and indices
            topk_scores, topk_indices = torch.topk(scores, k=top_k, dim=-1)  # [B, seq_len, top_k]

            # Apply softmax to top-k scores
            attn_weights = F.softmax(topk_scores, dim=-1)  # [B, seq_len, top_k]

            # Gather top-k values
            # topk_indices: [B, seq_len, top_k]
            # V: [B, num_chunks, d_model]
            # Need to expand indices for gathering
            topk_indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, -1,
                                                                      d_model)  # [B, seq_len, top_k, d_model]
            V_expanded = V.unsqueeze(1).expand(-1, seq_len, -1, -1)  # [B, seq_len, num_chunks, d_model]
            topk_values = torch.gather(V_expanded, dim=2, index=topk_indices_expanded)  # [B, seq_len, top_k, d_model]

            # Weighted sum of top-k values
            retrieved = torch.matmul(attn_weights.unsqueeze(-2), topk_values).squeeze(-2)  # [B, seq_len, d_model]

        else:
            # Use all memory chunks
            attn_weights = F.softmax(scores, dim=-1)  # [B, seq_len, num_chunks]
            retrieved = torch.matmul(attn_weights, V)  # [B, seq_len, d_model]

        return retrieved, attn_weights


class LSTMMemorySimple(nn.Module):
    """
    Simplified LSTM-based memory that only uses the final hidden state.
    This is the most straightforward sequential memory baseline.
    """

    def __init__(self, d_model, num_layers=1, bidirectional=True, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.hidden_dim = d_model // 2 if bidirectional else d_model

        # LSTM for processing memory chunks
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=self.hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Project final hidden state to match query dimension
        lstm_output_dim = d_model if bidirectional else self.hidden_dim
        self.output_proj = nn.Linear(lstm_output_dim, d_model)

    def forward(self, query, memory, top_k=None, attn_mask=None):
        """
        Retrieve from LSTM-compressed memory (using only final hidden state).

        Args:
            query: [B, seq_len, d_model] - query representations (not used in simple version)
            memory: [B, num_chunks, d_model] - chunk-level memory
            top_k: ignored (for API compatibility)
            attn_mask: [B, num_chunks] - mask for valid memory chunks

        Returns:
            retrieved: [B, seq_len, d_model] - retrieved memory (broadcasted final state)
            attn_weights: None (for API compatibility)
        """
        B, num_chunks, d_model = memory.size()
        seq_len = query.size(1)

        # Apply mask by zeroing out invalid chunks
        if attn_mask is not None:
            mask_expanded = attn_mask.unsqueeze(-1).expand_as(memory)
            memory = memory * mask_expanded

        # Process memory sequentially with LSTM
        lstm_out, (h_n, c_n) = self.lstm(memory)

        # Use final hidden state as compressed memory
        if self.bidirectional:
            # Concatenate forward and backward final states
            # h_n: [num_layers * 2, B, hidden_dim]
            h_forward = h_n[-2]  # [B, hidden_dim]
            h_backward = h_n[-1]  # [B, hidden_dim]
            final_state = torch.cat([h_forward, h_backward], dim=-1)  # [B, d_model]
        else:
            final_state = h_n[-1]  # [B, hidden_dim]

        # Project to output dimension
        compressed = self.output_proj(final_state)  # [B, d_model]

        # Broadcast to match query sequence length
        retrieved = compressed.unsqueeze(1).expand(-1, seq_len, -1)  # [B, seq_len, d_model]

        return retrieved, None