"""Multi-head attention with Rotary Position Embeddings (RoPE) for Gemini model."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Tuple
import functools

from models.embeddings.position_embedding import apply_rotary_emb


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    More efficient than LayerNorm as it doesn't use mean centering.
    """

    dim: int
    eps: float = 1e-6

    def setup(self):
        self.weight = self.param(
            "weight", nn.initializers.ones, (self.dim,)
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Apply RMSNorm to input.

        Args:
            x: Input tensor of shape (..., dim)

        Returns:
            Normalized tensor of same shape
        """
        # Compute RMS
        rms = jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + self.eps)

        # Normalize and scale
        x_normed = x / rms
        return self.weight * x_normed


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention with grouped-query attention and RoPE.

    Grouped-query attention uses fewer key/value heads than query heads for efficiency.
    Each KV head is shared across multiple query heads.

    Attributes:
        dim: Model dimension
        n_heads: Number of query heads
        n_kv_heads: Number of key/value heads (for grouped-query attention)
        dropout_rate: Dropout probability
        use_bias: Whether to use bias in projections
    """

    dim: int
    n_heads: int
    n_kv_heads: int
    dropout_rate: float = 0.0
    use_bias: bool = False

    def setup(self):
        assert self.dim % self.n_heads == 0, "dim must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.head_dim = self.dim // self.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads  # Number of query heads per KV head

        # Projections
        self.wq = nn.Dense(
            self.n_heads * self.head_dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.wk = nn.Dense(
            self.n_kv_heads * self.head_dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.wv = nn.Dense(
            self.n_kv_heads * self.head_dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.wo = nn.Dense(
            self.dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )

        self.dropout = nn.Dropout(rate=self.dropout_rate)

    def __call__(
        self,
        x: jnp.ndarray,
        freqs_cis: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """
        Apply multi-head attention with RoPE.

        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            freqs_cis: Precomputed RoPE frequencies of shape (seq_len, head_dim // 2)
            mask: Optional attention mask of shape (batch, seq_len, seq_len)
            deterministic: Whether to apply dropout (False during training)

        Returns:
            Output tensor of shape (batch, seq_len, dim)
        """
        batch_size, seq_len, _ = x.shape

        # Compute Q, K, V projections
        xq = self.wq(x)  # (batch, seq_len, n_heads * head_dim)
        xk = self.wk(x)  # (batch, seq_len, n_kv_heads * head_dim)
        xv = self.wv(x)  # (batch, seq_len, n_kv_heads * head_dim)

        # Reshape to separate heads
        xq = xq.reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        xk = xk.reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # Apply rotary embeddings
        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)

        # Repeat KV heads for grouped-query attention
        if self.n_rep > 1:
            xk = self._repeat_kv(xk, self.n_rep)
            xv = self._repeat_kv(xv, self.n_rep)

        # Transpose for attention computation: (batch, n_heads, seq_len, head_dim)
        xq = jnp.transpose(xq, (0, 2, 1, 3))
        xk = jnp.transpose(xk, (0, 2, 1, 3))
        xv = jnp.transpose(xv, (0, 2, 1, 3))

        # Compute attention scores
        scores = jnp.matmul(xq, jnp.transpose(xk, (0, 1, 3, 2)))  # (batch, n_heads, seq_len, seq_len)
        scores = scores / jnp.sqrt(self.head_dim)

        # Apply mask if provided (for causal attention)
        if mask is not None:
            # Ensure mask is broadcastable
            if mask.ndim == 2:  # (seq_len, seq_len)
                mask = jnp.expand_dims(mask, axis=(0, 1))  # (1, 1, seq_len, seq_len)
            elif mask.ndim == 3:  # (batch, seq_len, seq_len)
                mask = jnp.expand_dims(mask, axis=1)  # (batch, 1, seq_len, seq_len)

            # Apply mask (use large negative value for masked positions)
            scores = jnp.where(mask, scores, jnp.finfo(scores.dtype).min)

        # Compute attention weights
        attn_weights = jax.nn.softmax(scores, axis=-1)
        attn_weights = self.dropout(attn_weights, deterministic=deterministic)

        # Apply attention to values
        output = jnp.matmul(attn_weights, xv)  # (batch, n_heads, seq_len, head_dim)

        # Transpose back and reshape
        output = jnp.transpose(output, (0, 2, 1, 3))  # (batch, seq_len, n_heads, head_dim)
        output = output.reshape(batch_size, seq_len, self.n_heads * self.head_dim)

        # Final output projection
        output = self.wo(output)

        return output

    @staticmethod
    def _repeat_kv(x: jnp.ndarray, n_rep: int) -> jnp.ndarray:
        """
        Repeat key/value heads for grouped-query attention.

        Args:
            x: Tensor of shape (batch, seq_len, n_kv_heads, head_dim)
            n_rep: Number of repetitions

        Returns:
            Tensor of shape (batch, seq_len, n_kv_heads * n_rep, head_dim)
        """
        if n_rep == 1:
            return x

        batch_size, seq_len, n_kv_heads, head_dim = x.shape

        # Repeat each head n_rep times
        x = jnp.repeat(x, n_rep, axis=2)  # (batch, seq_len, n_kv_heads * n_rep, head_dim)

        return x


def create_causal_mask(seq_len: int) -> jnp.ndarray:
    """
    Create a causal attention mask for autoregressive generation.

    Args:
        seq_len: Sequence length

    Returns:
        Boolean mask of shape (seq_len, seq_len) where True indicates positions that can be attended to
    """
    mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    return mask
