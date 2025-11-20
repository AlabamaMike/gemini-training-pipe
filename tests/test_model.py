"""Tests for Gemini model components."""

import pytest
import jax
import jax.numpy as jnp

from models.gemini_model import GeminiModel
from models.transformer.attention import MultiHeadAttention, create_causal_mask
from models.transformer.feedforward import FeedForward
from models.embeddings.position_embedding import precompute_freqs_cis, apply_rotary_emb


class TestPositionEmbeddings:
    """Test RoPE position embeddings."""

    def test_precompute_freqs_cis(self):
        """Test frequency precomputation."""
        dim = 64
        seq_len = 128

        freqs_cis = precompute_freqs_cis(dim, seq_len)

        assert freqs_cis.shape == (seq_len, dim // 2)
        assert freqs_cis.dtype == jnp.complex64

    def test_apply_rotary_emb(self):
        """Test applying rotary embeddings."""
        batch_size = 2
        seq_len = 16
        n_heads = 4
        head_dim = 64

        # Create dummy query and key
        xq = jax.random.normal(jax.random.PRNGKey(0), (batch_size, seq_len, n_heads, head_dim))
        xk = jax.random.normal(jax.random.PRNGKey(1), (batch_size, seq_len, n_heads, head_dim))

        # Precompute frequencies
        freqs_cis = precompute_freqs_cis(head_dim, seq_len)

        # Apply rotary embeddings
        xq_rot, xk_rot = apply_rotary_emb(xq, xk, freqs_cis)

        # Check shapes are preserved
        assert xq_rot.shape == xq.shape
        assert xk_rot.shape == xk.shape


class TestAttention:
    """Test attention mechanism."""

    def test_multihead_attention_shape(self):
        """Test that attention produces correct output shape."""
        batch_size = 2
        seq_len = 16
        dim = 256
        n_heads = 8
        n_kv_heads = 4

        # Create attention module
        attention = MultiHeadAttention(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
        )

        # Initialize parameters
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (batch_size, seq_len, dim))
        freqs_cis = precompute_freqs_cis(dim // n_heads, seq_len)

        variables = attention.init(rng, x, freqs_cis, deterministic=True)

        # Forward pass
        output = attention.apply(variables, x, freqs_cis, deterministic=True)

        # Check output shape
        assert output.shape == (batch_size, seq_len, dim)

    def test_causal_mask(self):
        """Test causal mask creation."""
        seq_len = 8
        mask = create_causal_mask(seq_len)

        assert mask.shape == (seq_len, seq_len)

        # Check that it's lower triangular
        for i in range(seq_len):
            for j in range(seq_len):
                if j <= i:
                    assert mask[i, j] == True
                else:
                    assert mask[i, j] == False


class TestFeedForward:
    """Test feed-forward network."""

    def test_feedforward_shape(self):
        """Test that feedforward produces correct output shape."""
        batch_size = 2
        seq_len = 16
        dim = 256
        hidden_dim = 1024

        # Create feedforward module
        ffn = FeedForward(dim=dim, hidden_dim=hidden_dim)

        # Initialize parameters
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (batch_size, seq_len, dim))

        variables = ffn.init(rng, x, deterministic=True)

        # Forward pass
        output = ffn.apply(variables, x, deterministic=True)

        # Check output shape
        assert output.shape == (batch_size, seq_len, dim)


class TestGeminiModel:
    """Test complete Gemini model."""

    def test_model_initialization(self):
        """Test that model initializes correctly."""
        model = GeminiModel.create_small()

        # Check model is created
        assert model is not None

    def test_model_forward_pass(self):
        """Test forward pass through model."""
        batch_size = 2
        seq_len = 16

        # Create small model
        model = GeminiModel.create_small()

        # Initialize parameters
        rng = jax.random.PRNGKey(0)
        input_ids = jax.random.randint(rng, (batch_size, seq_len), 0, model.vocab_size)

        variables = model.init(rng, input_ids, deterministic=True)

        # Forward pass
        logits = model.apply(variables, input_ids, deterministic=True)

        # Check output shape
        assert logits.shape == (batch_size, seq_len, model.vocab_size)

    def test_model_parameter_count(self):
        """Test that parameter count is reasonable."""
        model = GeminiModel.create_small()

        rng = jax.random.PRNGKey(0)
        input_ids = jnp.ones((1, 16), dtype=jnp.int32)

        variables = model.init(rng, input_ids, deterministic=True)
        params = variables['params']

        param_count = sum(p.size for p in jax.tree_util.tree_leaves(params))

        # Small model should have a reasonable number of parameters
        assert param_count > 1_000_000  # At least 1M parameters
        assert param_count < 100_000_000  # Less than 100M parameters


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
