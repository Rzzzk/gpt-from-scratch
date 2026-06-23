import torch
import torch.nn as nn
from src.blocks.base import BaseBlock

class LayerNormBlock(BaseBlock):
    """
    Configurable Layer Normalization Block applied across the hidden dimension.
    """
    def __init__(self, hidden_dim: int, eps: float = 1e-5):
        super().__init__()
        # PyTorch's native LayerNorm handles learnable weight (gamma) and bias (beta) parameters
        self.layer_norm = nn.LayerNorm(normalized_shape=hidden_dim, eps=eps)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Hidden states tensor of shape (batch_size, seq_len, hidden_dim)
            
        Returns:
            torch.Tensor: Normalized hidden states of shape (batch_size, seq_len, hidden_dim)
        """
        return self.layer_norm(x)