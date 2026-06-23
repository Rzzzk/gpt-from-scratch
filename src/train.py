import os
import json
import torch
from torch.optim import AdamW
from tqdm import tqdm

from src.architecture import GPT
from src.dataset import CharacterTokenizer, create_dataloader

def train():
    # ==========================================
    # 1. Hyperparameters & Configuration
    # ==========================================
    # Architecture
    hidden_dim = 128
    num_heads = 4
    num_layers = 4
    max_seq_len = 64
    dropout = 0.1
    
    # Training
    batch_size = 32
    learning_rate = 3e-4
    epochs = 5
    
    # Paths
    data_path = "data/raw/input.txt"
    experiment_dir = "experiments/run_1"
    os.makedirs(experiment_dir, exist_ok=True)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # ==========================================
    # 2. Data Preparation
    # ==========================================
    # Load raw text
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Please place a training text file at {data_path}")

    # Initialize Tokenizer and DataLoader
    tokenizer = CharacterTokenizer(raw_text)
    dataloader = create_dataloader(raw_text, tokenizer, max_seq_len, batch_size)
    
    # Save the tokenizer mappings so we can decode generated text later
    with open(os.path.join(experiment_dir, "tokenizer.json"), "w") as f:
        json.dump({"stoi": tokenizer.stoi, "itos": tokenizer.itos}, f)

    # ==========================================
    # 3. Model Initialization
    # ==========================================
    model = GPT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)

    # Standard optimizer for Transformer models
    optimizer = AdamW(model.parameters(), lr=learning_rate)

    # ==========================================
    # 4. The Training Loop
    # ==========================================
    # Experiment tracking log
    history = {"loss": []}
    
    model.train()
    for epoch in range(epochs):
        # Progress bar for the epoch
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0.0
        
        for batch_idx, (x, y) in enumerate(progress_bar):
            # Move data to the active device
            x, y = x.to(device), y.to(device)
            
            # 1. Clear previous gradients
            optimizer.zero_grad()
            
            # 2. Forward pass
            logits, loss = model(x, targets=y)
            
            # 3. Backward pass (calculate gradients)
            loss.backward()
            
            # 4. Update weights
            optimizer.step()
            
            # Tracking
            batch_loss = loss.item()
            epoch_loss += batch_loss
            history["loss"].append(batch_loss)
            
            # Update progress bar UI
            progress_bar.set_postfix({"loss": f"{batch_loss:.4f}"})
            
    # ==========================================
    # 5. Save Artifacts
    # ==========================================
    # Save the model weights
    torch.save(model.state_dict(), os.path.join(experiment_dir, "model_weights.pt"))
    
    # Save the experiment logs
    with open(os.path.join(experiment_dir, "training_log.json"), "w") as f:
        json.dump(history, f)
        
    print(f"\nTraining complete. Artifacts saved to {experiment_dir}")

if __name__ == "__main__":
    train()