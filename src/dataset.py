import torch
from torch.utils.data import Dataset, DataLoader

class CharacterTokenizer:
    """
    A configurable character-level tokenizer.
    Maps characters to integers and vice versa.
    """
    def __init__(self, text: str):
        # Extract unique characters and sort them to ensure consistent vocabulary order
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        
        # Build lookup dictionaries
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, string: str) -> list[int]:
        """Convert a raw string into a list of token integer IDs."""
        return [self.stoi[c] for c in string if c in self.stoi]

    def decode(self, tokens: list[int]) -> str:
        """Convert a list of token integer IDs back into a string."""
        return ''.join([self.itos[t] for t in tokens])


class GPTDataset(Dataset):
    """
    PyTorch Dataset that extracts causal sequence pairs (X, Y) from raw text.
    """
    def __init__(self, text: str, tokenizer: CharacterTokenizer, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        # Encode the entire raw text corpus into a giant integer tensor
        self.data = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)

    def __len__(self) -> int:
        # The number of valid starting indexes we can pull sequences from
        return len(self.data) - self.max_seq_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            x: Input chunk of shape (max_seq_len)
            y: Target chunk of shape (max_seq_len), shifted right by 1 token
        """
        chunk = self.data[idx : idx + self.max_seq_len + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def create_dataloader(text: str, tokenizer: CharacterTokenizer, max_seq_len: int, 
                      batch_size: int, shuffle: bool = True) -> DataLoader:
    """
    Helper factory function to instantly generate a standard PyTorch DataLoader.
    """
    dataset = GPTDataset(text, tokenizer, max_seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)
    return dataloader