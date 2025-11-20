"""Transformer block with pre-normalization for Gemini model."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional

from models.transformer.attention import MultiHeadAttention, RMSNorm
from models.transformer.feedforward import FeedForward


class TransformerBlock(nn.Module):
    """
    Transformer decoder block with pre-normalization architecture.

    Pre-normalization (Pre-LN) applies normalization before each sub-layer,
    which improves training stability for deep networks.

    Architecture:
        x = x + Attention(RMSNorm(x))
        x = x + FeedForward(RMSNorm(x))

    Attributes:
        dim: Model dimension
        n_heads: Number of attention heads
        n_kv_heads: Number of key/value heads (for grouped-query attention)
        hidden_dim: Hidden dimension for feed-forward network
        dropout_rate: Dropout probability
        use_bias: Whether to use bias in linear layers
    """

    dim: int
    n_heads: int
    n_kv_heads: int
    hidden_dim: int
    dropout_rate: float = 0.0
    use_bias: bool = False

    def setup(self):
        # Pre-normalization layers
        self.attention_norm = RMSNorm(dim=self.dim)
        self.ffn_norm = RMSNorm(dim=self.dim)

        # Attention mechanism
        self.attention = MultiHeadAttention(
            dim=self.dim,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            dropout_rate=self.dropout_rate,
            use_bias=self.use_bias,
        )

        # Feed-forward network
        self.feed_forward = FeedForward(
            dim=self.dim,
            hidden_dim=self.hidden_dim,
            dropout_rate=self.dropout_rate,
            use_bias=self.use_bias,
        )

    def __call__(
        self,
        x: jnp.ndarray,
        freqs_cis: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """
        Apply transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            freqs_cis: Precomputed RoPE frequencies
            mask: Optional attention mask
            deterministic: Whether to apply dropout (False during training)

        Returns:
            Output tensor of shape (batch, seq_len, dim)
        """
        # Self-attention with pre-normalization and residual connection
        h = x + self.attention(
            self.attention_norm(x),
            freqs_cis=freqs_cis,
            mask=mask,
            deterministic=deterministic,
        )

        # Feed-forward with pre-normalization and residual connection
        out = h + self.feed_forward(
            self.ffn_norm(h),
            deterministic=deterministic,
        )

        return out
