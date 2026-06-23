import torch
import torch.nn as nn
from src.blocks.base import BaseBlock

class TransformerEmbedding(BaseBlock):
    """
    Configurable Embedding Block that combines Token Embeddings 
    and Absolute Learned Positional Embeddings.
    """
    def __init__(self, vocab_size: int, hidden_dim: int, max_seq_len: int):
        super().__init__()
        # Token embedding lookup table
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        # Learned positional embedding lookup table
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Integer token IDs of shape (batch_size, seq_len)
            
        Returns:
            torch.Tensor: Embedded continuous vectors of shape (batch_size, seq_len, hidden_dim)
        """
        batch_size, seq_len = x.shape
        
        # Create token positions on the fly matching the device of the input tensor
        positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device) # Shape: (seq_len)
        
        # Broaden positions across the batch implicitly during addition
        tok_emb = self.token_embedding(x)          # Shape: (batch_size, seq_len, hidden_dim)
        pos_emb = self.position_embedding(positions) # Shape: (seq_len, hidden_dim)
        
        # Combine the semantic meaning and positional meaning
        return tok_emb + pos_emb