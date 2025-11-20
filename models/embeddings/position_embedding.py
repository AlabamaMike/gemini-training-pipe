"""Rotary Position Embeddings (RoPE) implementation for Gemini model."""

import jax
import jax.numpy as jnp
from typing import Tuple


def precompute_freqs_cis(dim: int, seq_len: int, theta: float = 10000.0) -> jnp.ndarray:
    """
    Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    Args:
        dim: Dimension of the embedding (should be head_dim)
        seq_len: Maximum sequence length
        theta: Base for the geometric progression (default: 10000.0)

    Returns:
        Complex tensor of shape (seq_len, dim // 2) containing precomputed frequencies
    """
    # Compute the inverse frequencies
    freqs = 1.0 / (theta ** (jnp.arange(0, dim, 2)[: (dim // 2)].astype(jnp.float32) / dim))

    # Create position indices
    t = jnp.arange(seq_len, dtype=jnp.float32)

    # Outer product to get all position-frequency combinations
    freqs = jnp.outer(t, freqs)

    # Convert to complex exponentials (e^(i*theta) = cos(theta) + i*sin(theta))
    freqs_cis = jnp.exp(1j * freqs)

    return freqs_cis


def apply_rotary_emb(
    xq: jnp.ndarray,
    xk: jnp.ndarray,
    freqs_cis: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Apply rotary embeddings to query and key tensors.

    Args:
        xq: Query tensor of shape (batch, seq_len, n_heads, head_dim)
        xk: Key tensor of shape (batch, seq_len, n_kv_heads, head_dim)
        freqs_cis: Precomputed frequency tensor of shape (seq_len, head_dim // 2)

    Returns:
        Tuple of (query, key) with rotary embeddings applied
    """
    # Reshape query and key to complex numbers
    # Split last dimension into pairs and convert to complex
    xq_complex = _to_complex(xq)  # (batch, seq_len, n_heads, head_dim // 2)
    xk_complex = _to_complex(xk)  # (batch, seq_len, n_kv_heads, head_dim // 2)

    # Reshape freqs_cis to match the batch structure
    # freqs_cis shape: (seq_len, head_dim // 2)
    # We need to broadcast it to (batch, seq_len, 1, head_dim // 2)
    seq_len = xq.shape[1]
    freqs_cis = freqs_cis[:seq_len]
    freqs_cis = jnp.expand_dims(freqs_cis, axis=(0, 2))  # (1, seq_len, 1, head_dim // 2)

    # Apply rotation by multiplying with the complex exponentials
    xq_rotated = xq_complex * freqs_cis
    xk_rotated = xk_complex * freqs_cis

    # Convert back to real representation
    xq_out = _to_real(xq_rotated)
    xk_out = _to_real(xk_rotated)

    return xq_out, xk_out


def _to_complex(x: jnp.ndarray) -> jnp.ndarray:
    """
    Convert real tensor to complex by pairing adjacent elements.

    Args:
        x: Real tensor of shape (..., dim) where dim is even

    Returns:
        Complex tensor of shape (..., dim // 2)
    """
    # Split the last dimension into pairs
    x_reshaped = x.reshape(x.shape[:-1] + (x.shape[-1] // 2, 2))

    # Convert pairs to complex numbers (real, imag)
    x_complex = x_reshaped[..., 0] + 1j * x_reshaped[..., 1]

    return x_complex


def _to_real(x_complex: jnp.ndarray) -> jnp.ndarray:
    """
    Convert complex tensor back to real by interleaving real and imaginary parts.

    Args:
        x_complex: Complex tensor of shape (..., dim // 2)

    Returns:
        Real tensor of shape (..., dim)
    """
    # Stack real and imaginary parts
    x_real = jnp.stack([jnp.real(x_complex), jnp.imag(x_complex)], axis=-1)

    # Reshape to interleave real and imaginary parts
    original_shape = x_complex.shape[:-1] + (x_complex.shape[-1] * 2,)
    x_out = x_real.reshape(original_shape)

    return x_out
