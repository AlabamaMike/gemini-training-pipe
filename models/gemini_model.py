"""Gemini model interface (Phase 1: Text-only)."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Dict, Any

from models.transformer.decoder import GeminiDecoder


class GeminiModel(nn.Module):
    """
    Gemini model interface for text-only training (Phase 1).

    This wraps the GeminiDecoder and provides a clean interface for training and inference.
    In later phases, this will be extended to support multimodal inputs.

    Attributes:
        vocab_size: Size of the vocabulary
        dim: Model dimension
        n_layers: Number of transformer layers
        n_heads: Number of attention heads
        n_kv_heads: Number of key/value heads
        hidden_dim: Hidden dimension for FFN
        max_seq_len: Maximum sequence length
        dropout_rate: Dropout probability
        use_bias: Whether to use bias in linear layers
        rope_theta: RoPE theta parameter
    """

    vocab_size: int = 256000  # Default from paper
    dim: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 8
    hidden_dim: int = 8192
    max_seq_len: int = 2048
    dropout_rate: float = 0.1
    use_bias: bool = False
    rope_theta: float = 10000.0

    def setup(self):
        self.decoder = GeminiDecoder(
            vocab_size=self.vocab_size,
            dim=self.dim,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            hidden_dim=self.hidden_dim,
            max_seq_len=self.max_seq_len,
            dropout_rate=self.dropout_rate,
            use_bias=self.use_bias,
            rope_theta=self.rope_theta,
        )

    def __call__(
        self,
        input_ids: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """
        Forward pass through the model.

        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            mask: Optional attention mask
            deterministic: Whether in inference mode

        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        return self.decoder(input_ids, mask=mask, deterministic=deterministic)

    @classmethod
    def create_small(cls, **kwargs) -> 'GeminiModel':
        """Create a small model for testing."""
        defaults = {
            'dim': 512,
            'n_layers': 8,
            'n_heads': 8,
            'n_kv_heads': 4,
            'hidden_dim': 2048,
            'max_seq_len': 1024,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def create_medium(cls, **kwargs) -> 'GeminiModel':
        """Create a medium-sized model."""
        defaults = {
            'dim': 2048,
            'n_layers': 24,
            'n_heads': 16,
            'n_kv_heads': 8,
            'hidden_dim': 8192,
            'max_seq_len': 2048,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def create_large(cls, **kwargs) -> 'GeminiModel':
        """Create a large model."""
        defaults = {
            'dim': 4096,
            'n_layers': 32,
            'n_heads': 32,
            'n_kv_heads': 16,
            'hidden_dim': 16384,
            'max_seq_len': 4096,
        }
        defaults.update(kwargs)
        return cls(**defaults)


def create_model(config: Dict[str, Any]) -> GeminiModel:
    """
    Create a Gemini model from a configuration dictionary.

    Args:
        config: Configuration dictionary with model parameters

    Returns:
        Initialized GeminiModel
    """
    return GeminiModel(**config)
