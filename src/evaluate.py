import os
import json
import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from src.architecture import GPT
from src.dataset import CharacterTokenizer

class Evaluator:
    """
    Evaluates a trained GPT model by calculating Perplexity and visualizing training logs.
    """
    def __init__(self, experiment_dir="experiments/run_1", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.experiment_dir = experiment_dir
        
        # 1. Load Tokenizer
        vocab_path = os.path.join(experiment_dir, "tokenizer.json")
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
            
        self.tokenizer = CharacterTokenizer("")
        self.tokenizer.stoi = vocab["stoi"]
        self.tokenizer.itos = {int(k): v for k, v in vocab["itos"].items()}
        self.tokenizer.vocab_size = len(self.tokenizer.stoi)
        
        # 2. Initialize Model Architecture
        self.max_seq_len = 64
        self.model = GPT(
            vocab_size=self.tokenizer.vocab_size,
            hidden_dim=128,
            num_heads=4,
            max_seq_len=self.max_seq_len,
            num_layers=4,
            dropout=0.0 # Crucial: no dropout during evaluation!
        ).to(self.device)
        
        # 3. Load Weights
        weights_path = os.path.join(experiment_dir, "model_weights.pt")
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=True))
        self.model.eval()

    def plot_training_loss(self):
        """
        Reads the training log and plots the loss curve to visualize learning.
        """
        log_path = os.path.join(self.experiment_dir, "training_log.json")
        if not os.path.exists(log_path):
            print("No training log found. Skipping plot.")
            return
            
        with open(log_path, "r") as f:
            history = json.load(f)
            
        plt.figure(figsize=(10, 6))
        plt.plot(history["loss"], label="Training Loss", color="#1f77b4", alpha=0.8)
        plt.title("Model Training Loss Curve")
        plt.xlabel("Batch Number (Steps)")
        plt.ylabel("Cross-Entropy Loss")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        
        save_path = os.path.join(self.experiment_dir, "loss_curve.png")
        plt.savefig(save_path)
        print(f"Loss curve plotted and saved to: {save_path}")

    def calculate_perplexity(self, text: str) -> float:
        """
        Calculates the perplexity of the model on a given string of text.
        Perplexity = exp(Average Cross-Entropy Loss)
        """
        # Encode the evaluation text
        tokens = self.tokenizer.encode(text)
        
        # If the text is too short, we can't meaningfully evaluate it
        if len(tokens) <= self.max_seq_len:
            raise ValueError(f"Text must be longer than max_seq_len ({self.max_seq_len})")
            
        # Convert to tensor and add batch dimension
        data = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            # Sliding window evaluation (stride = max_seq_len)
            for i in range(0, data.size(1) - self.max_seq_len, self.max_seq_len):
                # Input sequence
                x = data[:, i : i + self.max_seq_len]
                # Target sequence (shifted by 1)
                y = data[:, i + 1 : i + self.max_seq_len + 1]
                
                # Forward pass
                logits, loss = self.model(x, targets=y)
                total_loss += loss.item()
                num_batches += 1
                
        # Calculate average loss across all chunks
        avg_loss = total_loss / num_batches
        
        # Perplexity is e^(loss)
        perplexity = math.exp(avg_loss)
        return perplexity

if __name__ == "__main__":
    print("Initializing Evaluator...")
    evaluator = Evaluator()
    
    print("\n--- 1. Visualizing Training Process ---")
    evaluator.plot_training_loss()
    
    print("\n--- 2. Calculating Model Perplexity ---")
    # A short snippet to test perplexity. 
    # For a real evaluation, load a dedicated 'test.txt' file.
    eval_text = (
        "O Romeo, Romeo! wherefore art thou Romeo? "
        "Deny thy father and refuse thy name; "
        "Or, if thou wilt not, be but sworn my love, "
        "And I'll no longer be a Capulet."
    )
    
    try:
        ppl = evaluator.calculate_perplexity(eval_text)
        print(f"Evaluation Text Length: {len(eval_text)} characters")
        print(f"Calculated Perplexity: {ppl:.2f}")
        print("\nIntuition: A perplexity of ~10 means the model is, on average,")
        print("guessing between 10 equally likely characters for every next step.")
    except Exception as e:
        print(f"Error calculating perplexity: {e}")