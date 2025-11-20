"""Token embedding layer for Gemini model."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional


class TokenEmbedding(nn.Module):
    """
    Token embedding layer that maps token IDs to dense embeddings.

    Attributes:
        vocab_size: Size of the vocabulary
        embed_dim: Dimension of the embeddings
        initializer: Weight initialization function
    """

    vocab_size: int
    embed_dim: int
    initializer: Optional[nn.initializers.Initializer] = None

    def setup(self):
        if self.initializer is None:
            # Use normal initialization with std = 1/sqrt(embed_dim)
            self.initializer = nn.initializers.normal(stddev=1.0 / jnp.sqrt(self.embed_dim))

        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            embedding_init=self.initializer,
        )

    def __call__(self, token_ids: jnp.ndarray) -> jnp.ndarray:
        """
        Embed token IDs to dense vectors.

        Args:
            token_ids: Integer token IDs of shape (batch, seq_len)

        Returns:
            Embedded tokens of shape (batch, seq_len, embed_dim)
        """
        return self.embedding(token_ids)

    def attend(self, query: jnp.ndarray) -> jnp.ndarray:
        """
        Compute logits over vocabulary by attending to embeddings.
        This is used for the output projection in language modeling.

        Args:
            query: Hidden states of shape (batch, seq_len, embed_dim)

        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        # Matrix multiply with embedding weights: (batch, seq_len, embed_dim) @ (embed_dim, vocab_size)
        embedding_table = self.embedding.embedding  # (vocab_size, embed_dim)
        logits = jnp.dot(query, embedding_table.T)  # (batch, seq_len, vocab_size)

        return logits
