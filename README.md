# Gemini Training Pipeline

A comprehensive implementation of the training pipeline described in the Gemini research paper (arXiv:2312.11805), using JAX and Flax to create a scalable multimodal transformer training infrastructure.

## Project Status

### Phase 1: Text-Only Foundation ✅ COMPLETED

Phase 1 has been successfully implemented with the following components:

#### Model Architecture
- ✅ Decoder-only Transformer with pre-normalization (Pre-LN)
- ✅ Multi-head attention with Rotary Position Embeddings (RoPE)
- ✅ Grouped-query attention for efficiency
- ✅ Feed-forward networks with SwiGLU activation
- ✅ RMSNorm for layer normalization
- ✅ Token embeddings with tied output projection

#### Data Pipeline
- ✅ SentencePiece tokenizer integration (256K vocabulary)
- ✅ Text preprocessing and quality filtering
- ✅ JSONL and text file data loading
- ✅ Dynamic batching with padding
- ✅ Data deduplication and safety filtering

#### Training Infrastructure
- ✅ AdamW optimizer with learning rate scheduling
- ✅ Warmup and cosine decay learning rate schedules
- ✅ Gradient clipping and mixed precision training (bfloat16)
- ✅ Cross-entropy loss for next-token prediction
- ✅ Training metrics (loss, accuracy, perplexity)

#### Reliability & Monitoring
- ✅ Disk-based checkpoint manager
- ✅ Checkpoint save/load functionality
- ✅ TensorBoard integration
- ✅ Metrics logging (JSON, console, TensorBoard)
- ✅ Training state management

## Installation

### Requirements
- Python 3.9+
- JAX with TPU/GPU support
- 16GB+ RAM (for small models)

### Setup

#### Option 1: Automated Setup (Recommended)

```bash
# Clone the repository
git clone https://github.com/AlabamaMike/gemini-training-pipe.git
cd gemini-training-pipe

# Run the setup script
./setup_venv.sh  # On Windows use: setup_venv.bat
```

The setup script will:
- Create a virtual environment
- Activate it
- Install all dependencies
- Optionally install development tools

#### Option 2: Manual Setup

```bash
# Clone the repository
git clone https://github.com/AlabamaMike/gemini-training-pipe.git
cd gemini-training-pipe

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -e .

# Or install with extras for development
pip install -e ".[dev,wandb]"
```

**Note:** Always activate the virtual environment before working on the project:
```bash
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

## Quick Start

### 1. Train a Tokenizer

First, train a SentencePiece tokenizer on your text data:

```bash
python data/tokenizer/train_tokenizer.py \
  --input-files /path/to/train1.txt /path/to/train2.txt \
  --model-prefix gemini_tokenizer \
  --vocab-size 256000
```

### 2. Prepare Training Data

Prepare your training data in JSONL format:

```jsonl
{"text": "This is the first training example."}
{"text": "This is the second training example."}
```

### 3. Train the Model

Start training with the provided script:

```bash
python scripts/train.py \
  --model-size small \
  --train-data /path/to/train.jsonl \
  --val-data /path/to/val.jsonl \
  --tokenizer-path gemini_tokenizer.model \
  --checkpoint-dir ./checkpoints \
  --log-dir ./logs \
  --max-steps 100000 \
  --batch-size 32
```

### 4. Resume Training

Resume from a checkpoint:

```bash
python scripts/train.py \
  --model-size small \
  --train-data /path/to/train.jsonl \
  --tokenizer-path gemini_tokenizer.model \
  --resume-from ./checkpoints/checkpoint_10000
```

## Model Sizes

The pipeline supports multiple model sizes:

| Size | Params | Dim | Layers | Heads | KV Heads | Hidden Dim |
|------|--------|-----|--------|-------|----------|------------|
| Small | ~100M | 512 | 8 | 8 | 4 | 2048 |
| Medium | ~1B | 2048 | 24 | 16 | 8 | 8192 |
| Large | ~10B | 4096 | 32 | 32 | 16 | 16384 |
| Ultra | ~100B+ | 8192 | 64 | 64 | 32 | 32768 |

## Project Structure

```
gemini-training-pipe/
├── configs/              # Configuration files
│   ├── model_config.py   # Model architecture settings
│   ├── training_config.py # Training hyperparameters
│   └── data_config.py    # Data pipeline settings
├── data/                 # Data processing
│   ├── tokenizer/        # SentencePiece tokenizer
│   ├── preprocessing/    # Text preprocessing
│   └── pipeline/         # Data loading and batching
├── models/               # Model architecture
│   ├── transformer/      # Transformer components
│   ├── embeddings/       # Token and position embeddings
│   └── gemini_model.py   # Complete model
├── training/             # Training infrastructure
│   ├── trainer.py        # Main training loop
│   ├── optimizer.py      # Optimizer and LR schedules
│   ├── loss.py           # Loss functions
│   └── gradient_utils.py # Gradient utilities
├── reliability/          # Fault tolerance
│   └── checkpoint_manager.py
├── monitoring/           # Metrics and logging
│   └── metrics_logger.py
├── scripts/              # Executable scripts
│   └── train.py          # Main training script
└── tests/                # Unit tests
```

## Configuration

### Model Configuration

```python
from configs.model_config import get_model_config

# Get predefined configuration
config = get_model_config("small")

# Or create custom configuration
from configs.model_config import ModelConfig

config = ModelConfig(
    vocab_size=256000,
    dim=2048,
    n_layers=24,
    n_heads=16,
    n_kv_heads=8,
    hidden_dim=8192,
    max_seq_len=2048,
    dropout_rate=0.1,
)
```

### Training Configuration

```python
from configs.training_config import get_training_config

config = get_training_config("small")
# Customize as needed
config.batch_size = 64
config.max_steps = 100000
```

## Features

### Current (Phase 1)
- ✅ Text-only transformer training
- ✅ Efficient attention with RoPE and grouped-query attention
- ✅ SentencePiece tokenization
- ✅ Checkpoint management
- ✅ TensorBoard logging
- ✅ Mixed precision training (bfloat16)

### Upcoming (Phase 2)
- 🔄 Vision encoder integration
- 🔄 Audio encoder (USM-style)
- 🔄 Multimodal data batching
- 🔄 Cross-modal attention

### Future (Phase 3+)
- 📋 Multi-pod distributed training with Pathways
- 📋 Model and data parallelism
- 📋 In-memory checkpoint redundancy
- 📋 Silent data corruption (SDC) detection
- 📋 Fault recovery system

## Testing

Run tests with pytest:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_model.py -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html
```

## Development

### Code Style

This project uses:
- **Black** for code formatting
- **isort** for import sorting
- **flake8** for linting
- **mypy** for type checking

```bash
# Format code
black .

# Sort imports
isort .

# Lint
flake8 .

# Type check
mypy .
```

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

## License

This project is licensed under the Apache License 2.0.

## Citation

If you use this code, please cite the original Gemini paper:

```bibtex
@article{gemini2023,
  title={Gemini: A Family of Highly Capable Multimodal Models},
  author={Gemini Team, Google},
  journal={arXiv preprint arXiv:2312.11805},
  year={2023}
}
```

## Acknowledgments

This implementation is based on the Gemini technical report (arXiv:2312.11805) and uses:
- [JAX](https://github.com/google/jax) for numerical computing
- [Flax](https://github.com/google/flax) for neural networks
- [Optax](https://github.com/deepmind/optax) for optimization
- [SentencePiece](https://github.com/google/sentencepiece) for tokenization

## Contact

For questions or issues, please open an issue on GitHub.
