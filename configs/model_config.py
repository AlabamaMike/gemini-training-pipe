"""Model architecture configuration for Gemini."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """
    Configuration for the Gemini model architecture.

    This defines all hyperparameters for the transformer model.
    """

    # Vocabulary
    vocab_size: int = 256000  # SentencePiece vocabulary size from paper

    # Model dimensions
    dim: int = 2048  # Model dimension (d_model)
    n_layers: int = 24  # Number of transformer layers
    n_heads: int = 16  # Number of attention heads
    n_kv_heads: int = 8  # Number of key/value heads (grouped-query attention)

    # Feed-forward network
    hidden_dim: int = 8192  # FFN hidden dimension (typically 4 * dim)

    # Sequence length
    max_seq_len: int = 2048  # Maximum sequence length

    # Regularization
    dropout_rate: float = 0.1  # Dropout probability
    use_bias: bool = False  # Whether to use bias in linear layers

    # Position embeddings
    rope_theta: float = 10000.0  # Base for RoPE frequency computation

    # Model variant
    model_size: str = "medium"  # Options: "small", "medium", "large", "ultra"

    def __post_init__(self):
        """Validate configuration after initialization."""
        assert self.dim % self.n_heads == 0, "dim must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert self.max_seq_len > 0, "max_seq_len must be positive"


# Predefined model configurations based on the Gemini paper

@dataclass
class SmallModelConfig(ModelConfig):
    """Small model for testing and debugging."""
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    hidden_dim: int = 2048
    max_seq_len: int = 1024
    model_size: str = "small"


@dataclass
class MediumModelConfig(ModelConfig):
    """Medium-sized model (similar to Gemini Pro scale)."""
    dim: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 8
    hidden_dim: int = 8192
    max_seq_len: int = 2048
    model_size: str = "medium"


@dataclass
class LargeModelConfig(ModelConfig):
    """Large model (approaching Gemini Ultra scale)."""
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 16
    hidden_dim: int = 16384
    max_seq_len: int = 4096
    model_size: str = "large"


@dataclass
class UltraModelConfig(ModelConfig):
    """Ultra-large model (Gemini Ultra scale)."""
    dim: int = 8192
    n_layers: int = 64
    n_heads: int = 64
    n_kv_heads: int = 32
    hidden_dim: int = 32768
    max_seq_len: int = 8192
    model_size: str = "ultra"


def get_model_config(model_size: str = "medium") -> ModelConfig:
    """
    Get a model configuration by size.

    Args:
        model_size: One of "small", "medium", "large", "ultra"

    Returns:
        ModelConfig for the specified size

    Raises:
        ValueError: If model_size is not recognized
    """
    configs = {
        "small": SmallModelConfig(),
        "medium": MediumModelConfig(),
        "large": LargeModelConfig(),
        "ultra": UltraModelConfig(),
    }

    if model_size not in configs:
        raise ValueError(
            f"Unknown model size: {model_size}. "
            f"Available sizes: {', '.join(configs.keys())}"
        )

    return configs[model_size]
