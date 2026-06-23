import torch
import torch.nn as nn
from src.blocks.base import BaseBlock
from src.blocks.attention import CausalSelfAttention
from src.blocks.mlp import PositionWiseMLP
from src.blocks.norm import LayerNormBlock

class TransformerBlock(BaseBlock):
    """
    A single repeating decoder block of the GPT architecture.
    Wires together Attention and MLP blocks with residual connections and Pre-LayerNorm.
    """
    def __init__(self, hidden_dim: int, num_heads: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        
        # Initialize our Lego bricks
        self.ln_1 = LayerNormBlock(hidden_dim)
        self.attn = CausalSelfAttention(hidden_dim, num_heads, max_seq_len, dropout)
        
        self.ln_2 = LayerNormBlock(hidden_dim)
        self.mlp = PositionWiseMLP(hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Hidden states from the previous layer (batch_size, seq_len, hidden_dim)
            
        Returns:
            torch.Tensor: Updated hidden states (batch_size, seq_len, hidden_dim)
        """
        # 1. First residual block: Pre-Norm -> Attention -> Add
        x = x + self.attn(self.ln_1(x))
        
        # 2. Second residual block: Pre-Norm -> MLP -> Add
        x = x + self.mlp(self.ln_2(x))
        
        return x