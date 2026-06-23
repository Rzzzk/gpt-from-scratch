import os
import json
import torch
import torch.nn.functional as F
from src.architecture import GPT

class TextGenerator:
    """
    Loads a trained GPT model and generates new text autoregressively.
    """
    def __init__(self, experiment_dir="experiments/run_1", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.experiment_dir = experiment_dir
        
        # 1. Load the Tokenizer mapping
        vocab_path = os.path.join(experiment_dir, "tokenizer.json")
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Tokenizer not found at {vocab_path}. Did you train the model?")
            
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
            
        self.stoi = vocab["stoi"]
        # JSON saves dictionary keys as strings, so we convert them back to integers
        self.itos = {int(k): v for k, v in vocab["itos"].items()}
        
        # 2. Initialize the Model architecture 
        # (Must match the exact hyperparameters used in train.py!)
        self.max_seq_len = 64
        self.model = GPT(
            vocab_size=len(self.stoi),
            hidden_dim=128,
            num_heads=4,
            max_seq_len=self.max_seq_len,
            num_layers=4,
            dropout=0.0  # Turn off dropout during generation!
        ).to(self.device)
        
        # 3. Load the trained weights
        weights_path = os.path.join(experiment_dir, "model_weights.pt")
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=True))
        
        # VERY IMPORTANT: Set model to evaluation mode 
        # (disables dropout and other training-specific behaviors)
        self.model.eval() 

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, tokens: list[int]) -> str:
        return ''.join([self.itos[t] for t in tokens])
        
    def generate(self, prompt: str, max_new_tokens: int = 100, 
                 temperature: float = 0.8, top_k: int = 10) -> str:
        """
        Generates text step-by-step.
        """
        # Convert prompt string to tensor of token IDs
        context = self.encode(prompt)
        x = torch.tensor(context, dtype=torch.long, device=self.device).unsqueeze(0) # Shape: (1, seq_len)
        
        # No gradients needed for generation, saves memory and speeds up computation
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # 1. Crop the context if it exceeds our model's maximum sequence length
                x_cropped = x[:, -self.max_seq_len:]
                
                # 2. Forward pass to get logits
                logits, _ = self.model(x_cropped)
                
                # 3. Focus only on the prediction for the last token in the sequence
                logits = logits[:, -1, :] # Shape: (1, vocab_size)
                
                # 4. Apply Temperature scaling
                logits = logits / temperature
                
                # 5. Apply Top-K filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                    
                # 6. Convert logits to probabilities
                probs = F.softmax(logits, dim=-1)
                
                # 7. Sample the next token ID from the probability distribution
                next_token = torch.multinomial(probs, num_samples=1) # Shape: (1, 1)
                
                # 8. Append the new token to our running sequence
                x = torch.cat((x, next_token), dim=1)
        
        # Convert the final list of token IDs back into a readable string
        return self.decode(x[0].tolist())

if __name__ == "__main__":
    print("Loading model and spinning up generator...")
    generator = TextGenerator()
    
    # Try experimenting with different prompts, temperatures, and max tokens!
    prompt = "ROMEO:\n"
    print(f"\n--- Prompt: '{prompt.strip()}' ---")
    
    generated_text = generator.generate(
        prompt=prompt, 
        max_new_tokens=400,   # How many characters to predict
        temperature=0.2,      # 0.1 = strictly safe, 1.0 = creative
        top_k=10              # Only pick from the top 10 most likely next characters
    )
    
    print(generated_text)