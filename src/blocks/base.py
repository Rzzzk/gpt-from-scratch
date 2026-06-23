import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseBlock(nn.Module, ABC):
    """
    Abstract Base Class for all Transformer 'Lego' components.
    Ensures structural consistency across different architectural designs.
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        Every block must implement a forward pass.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, hidden_dim)
            
        Returns:
            torch.Tensor: Output tensor, typically maintaining the same shape 
                          (batch_size, seq_len, hidden_dim) to allow stacking.
        """
        pass