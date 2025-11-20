"""Gemini transformer decoder model (text-only for Phase 1)."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Dict, Any

from models.embeddings.token_embedding import TokenEmbedding
from models.embeddings.position_embedding import precompute_freqs_cis
from models.transformer.attention import RMSNorm, create_causal_mask
from models.transformer.transformer_block import TransformerBlock


class GeminiDecoder(nn.Module):
    """
    Gemini transformer decoder model.

    This is a decoder-only transformer with:
    - Token embeddings
    - Rotary position embeddings (RoPE)
    - Multiple transformer blocks with pre-normalization
    - RMSNorm output normalization
    - Language modeling head (tied with input embeddings)

    Attributes:
        vocab_size: Size of the vocabulary
        dim: Model dimension
        n_layers: Number of transformer blocks
        n_heads: Number of attention heads
        n_kv_heads: Number of key/value heads (for grouped-query attention)
        hidden_dim: Hidden dimension for feed-forward networks
        max_seq_len: Maximum sequence length for position embeddings
        dropout_rate: Dropout probability
        use_bias: Whether to use bias in linear layers
        rope_theta: Base for RoPE frequency computation
    """

    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden_dim: int
    max_seq_len: int = 2048
    dropout_rate: float = 0.0
    use_bias: bool = False
    rope_theta: float = 10000.0

    def setup(self):
        # Token embeddings
        self.token_embedding = TokenEmbedding(
            vocab_size=self.vocab_size,
            embed_dim=self.dim,
        )

        # Precompute RoPE frequencies
        # Note: In Flax, we can't use self.variable() in setup for this,
        # so we'll compute it on the fly in __call__
        self.head_dim = self.dim // self.n_heads

        # Transformer blocks
        self.layers = [
            TransformerBlock(
                dim=self.dim,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                hidden_dim=self.hidden_dim,
                dropout_rate=self.dropout_rate,
                use_bias=self.use_bias,
            )
            for _ in range(self.n_layers)
        ]

        # Output normalization
        self.output_norm = RMSNorm(dim=self.dim)

    def __call__(
        self,
        input_ids: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """
        Forward pass through the decoder.

        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            mask: Optional attention mask of shape (batch, seq_len, seq_len) or (seq_len, seq_len)
            deterministic: Whether to apply dropout (False during training)

        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = input_ids.shape

        # Embed tokens
        h = self.token_embedding(input_ids)  # (batch, seq_len, dim)

        # Precompute RoPE frequencies for this sequence length
        freqs_cis = precompute_freqs_cis(
            dim=self.head_dim,
            seq_len=self.max_seq_len,
            theta=self.rope_theta,
        )

        # Create causal mask if not provided
        if mask is None:
            mask = create_causal_mask(seq_len)

        # Apply transformer blocks
        for layer in self.layers:
            h = layer(
                h,
                freqs_cis=freqs_cis,
                mask=mask,
                deterministic=deterministic,
            )

        # Output normalization
        h = self.output_norm(h)

        # Project to vocabulary (tied with input embeddings)
        logits = self.token_embedding.attend(h)

        return logits

    def init_weights(self, rng: jax.random.PRNGKey, input_shape: tuple) -> Dict[str, Any]:
        """
        Initialize model weights.

        Args:
            rng: Random number generator key
            input_shape: Shape of input (batch_size, seq_len)

        Returns:
            Initialized parameters
        """
        # Create dummy input
        dummy_input = jnp.ones(input_shape, dtype=jnp.int32)

        # Initialize parameters
        variables = self.init(rng, dummy_input, deterministic=True)

        return variables

    def count_parameters(self, variables: Dict[str, Any]) -> int:
        """
        Count the total number of trainable parameters.

        Args:
            variables: Model variables from init

        Returns:
            Total number of parameters
        """
        params = variables.get('params', variables)
        return sum(p.size for p in jax.tree_util.tree_leaves(params))
