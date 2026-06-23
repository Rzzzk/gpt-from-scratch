import torch
import torch.nn as nn
import torch.nn.functional as F
from src.blocks.base import BaseBlock

class PositionWiseMLP(BaseBlock):
    """
    Configurable Position-wise Feed-Forward Network.
    Expands the hidden representation and applies a non-linearity.
    """
    def __init__(self, hidden_dim: int, expansion_factor: int = 4, dropout: float = 0.1):
        super().__init__()
        inner_dim = hidden_dim * expansion_factor
        
        self.fc1 = nn.Linear(hidden_dim, inner_dim)
        self.fc2 = nn.Linear(inner_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Hidden states of shape (batch_size, seq_len, hidden_dim)
            
        Returns:
            torch.Tensor: Processed hidden states of shape (batch_size, seq_len, hidden_dim)
        """
        # GPT-2 and beyond typically use GELU instead of standard ReLU
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        x = self.dropout(x)
        return x