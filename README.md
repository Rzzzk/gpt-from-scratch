A clean, modular, and highly educational implementation of a decoder-only Transformer (GPT) built entirely from scratch using PyTorch. 

This project was designed with a "Lego brick" philosophy: every major component of the Transformer is abstracted into its own file with a unified interface. This makes it incredibly easy to read, modify, and scale.

## ✨ Features
* **Modular "Lego" Architecture:** Core components (Attention, MLP, Embedding, Norm) share a strict abstract interface (`BaseBlock`), making them easy to stack and rearrange.
* **Decoder-Only Causal Transformer:** Implements modern Pre-LayerNorm architecture, Multi-Head Causal Self-Attention, and position-wise MLPs.
* **Custom Data Pipeline:** Includes a character-level tokenizer and an autoregressive shifting PyTorch DataLoader.
* **Complete Training Engine:** Built-in training loop with Cross-Entropy loss tracking and automatic model checkpointing.
* **Autoregressive Generation:** Features Top-K filtering and Temperature scaling for creative or deterministic text generation.
* **Evaluation Suite:** Calculates mathematical Perplexity and generates visual training loss curves.

---

## 📂 Project Structure
```text
gpt_from_scratch/
├── data/
│   ├── raw/                 # Place your raw input.txt corpus here
│   └── processed/           # (Optional) For cached tokenized datasets
├── src/
│   ├── blocks/              # The "Lego Bricks" of the model
│   │   ├── base.py          # Abstract BaseBlock interface ensuring shape consistency
│   │   ├── embedding.py     # Token & Positional embeddings
│   │   ├── attention.py     # Causal Multi-Head Self-Attention
│   │   ├── mlp.py           # Position-wise Feed-Forward Network
│   │   ├── norm.py          # Layer Normalization
│   │   └── transformer_block.py # Wires Attention + MLP with residuals
│   ├── architecture.py      # The main GPT model stacking the blocks
│   ├── dataset.py           # CharacterTokenizer & PyTorch DataLoader
│   ├── train.py             # Optimization loop & artifact saving
│   ├── generate.py          # Autoregressive text generation
│   └── evaluate.py          # Perplexity calculation & loss curve plotting
├── experiments/             # Automatically stores model weights, vocab, and logs
└── pyproject.toml           # Project dependencies managed by uv

```

---

## 🚀 Getting Started

### 1. Prerequisites

This project uses [uv](https://github.com/astral-sh/uv), an extremely fast Python package manager.
If you don't have it installed:

```bash
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh

```

### 2. Setup the Environment

Initialize the environment and install dependencies:

```bash
uv venv
source .venv/bin/activate
uv add torch numpy datasets tqdm matplotlib

```

### 3. Get the Data

You need a raw text file to train the model. We highly recommend the 1MB "Tiny Shakespeare" dataset for quick training.
Download it directly into the data folder:

```bash
curl -o data/raw/input.txt [https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

```

---

## 🧠 Usage Guide

### Step 1: Train the Model

This script initializes the tokenizer, builds the GPT model, and trains it on `input.txt`. It saves `model_weights.pt`, `tokenizer.json`, and `training_log.json` into the `experiments/` directory.

```bash
python -m src.train

```

### Step 2: Generate Text

Once trained, use this script to load the model weights and make the AI generate new text autoregressively. You can tweak the `temperature` and `top_k` values inside the script to control creativity.

```bash
python -m src.generate

```

### Step 3: Evaluate Performance

Analyze how well your model learned by calculating its **Perplexity** (confusion level) and generating a `loss_curve.png` chart to visualize the training stability.

```bash
python -m src.evaluate

```

---

## 🛠️ Modifying the Architecture

Want to make the model bigger or smaller? Open `src/train.py` and adjust the hyperparameters in the configuration block:

* `hidden_dim`: The size of the continuous vectors (default: 128)
* `num_heads`: How many attention heads to split the dimension into (default: 4)
* `num_layers`: How many Transformer blocks to stack (default: 4)
* `max_seq_len`: The maximum context window the model can look back at (default: 64)

*Note: If you change these parameters, you must also update them in `src/generate.py` and `src/evaluate.py` to ensure the loaded model dimensions match your training setup.*

---

