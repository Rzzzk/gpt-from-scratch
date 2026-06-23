import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.blocks.base import BaseBlock

class CausalSelfAttention(BaseBlock):
    """
    Configurable Multi-Head Causal Self-Attention block.
    """
    def __init__(self, hidden_dim: int, num_heads: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be exactly divisible by num_heads"
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # Fused Q, K, V projection for efficiency
        self.c_attn = nn.Linear(hidden_dim, 3 * hidden_dim)
        
        # Output projection
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask to ensure attention is only applied to the left in the input sequence
        # We register it as a buffer so it's moved to the correct device automatically but not updated by the optimizer
        self.register_buffer(
            "bias", 
            torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.size() # x shape: (batch_size, seq_len, hidden_dim)

        # Calculate query, key, values for all heads in batch
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.hidden_dim, dim=2)
        
        # Reshape to (batch_size, num_heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Causal Attention: Q @ K^T / sqrt(d_k)
        # Using scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # Apply the causal mask (replace upper triangle with -inf so softmax outputs 0)
        att = att.masked_fill(self.bias[:, :, :seq_len, :seq_len] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Apply attention weights to values
        y = att @ v # Shape: (batch_size, num_heads, seq_len, head_dim)
        
        # Re-assemble all head outputs side by side
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)

        # Final linear projection
        y = self.resid_dropout(self.c_proj(y))
        return y