import torch
import torch.nn as nn
from src.blocks.base import BaseBlock
from src.blocks.embedding import TransformerEmbedding
from src.blocks.transformer_block import TransformerBlock
from src.blocks.norm import LayerNormBlock

class GPT(nn.Module):
    """
    The full GPT-style decoder-only Transformer model.
    Assembles modular Lego components programmatically.
    """
    def __init__(self, vocab_size: int, hidden_dim: int, num_heads: int, 
                 max_seq_len: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        
        # 1. Input Embedding Layer (Token + Position)
        self.embedding = TransformerEmbedding(
            vocab_size=vocab_size, 
            hidden_dim=hidden_dim, 
            max_seq_len=max_seq_len
        )
        
        # 2. Programmatic Stacking of Transformer Layers
        # This acts like chaining copies of our Lego blocks together
        self.layers = nn.ModuleList([
            TransformerBlock(
                hidden_dim=hidden_dim, 
                num_heads=num_heads, 
                max_seq_len=max_seq_len, 
                dropout=dropout
            ) for _ in range(num_layers)
        ])
        
        # 3. Final Layer Normalization (typical in modern Pre-LN architectures)
        self.ln_f = LayerNormBlock(hidden_dim)
        
        # 4. Language Modeling Head (projects hidden states back to vocabulary)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        
        # Weight tying: sharing weights between embedding and final linear projection
        # This significantly reduces parameter count and stabilizes training
        self.embedding.token_embedding.weight = self.lm_head.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        Args:
            idx (torch.Tensor): Integer token IDs of shape (batch_size, seq_len)
            targets (torch.Tensor, optional): Ground truth token IDs for calculating loss. 
                                              Shape: (batch_size, seq_len)
        """
        # Pass through the initial embedding block
        x = self.embedding(idx) # Shape: (batch_size, seq_len, hidden_dim)
        
        # Sequentially pass through each stacked Transformer block
        for layer in self.layers:
            x = layer(x)
            
        # Apply final normalization
        x = self.ln_f(x)
        
        # Project to logits across the vocabulary
        logits = self.lm_head(x) # Shape: (batch_size, seq_len, vocab_size)
        
        # Calculate loss if targets are provided (useful for clean training loop)
        loss = None
        if targets is not None:
            # Flatten tensors to match standard cross-entropy shape requirements
            batch_size, seq_len, vocab_size = logits.shape
            logits_flat = logits.view(batch_size * seq_len, vocab_size)
            targets_flat = targets.view(batch_size * seq_len)
            loss = nn.functional.cross_entropy(logits_flat, targets_flat)
            
        return logits, loss