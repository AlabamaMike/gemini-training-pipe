"""Feed-forward network with SwiGLU activation for Gemini model."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional


class FeedForward(nn.Module):
    """
    Feed-forward network with SwiGLU activation.

    SwiGLU is a gated activation function that has been shown to improve performance:
    SwiGLU(x) = Swish(W1 * x) ⊙ (W3 * x)
    where ⊙ is element-wise multiplication and Swish(x) = x * sigmoid(x)

    Attributes:
        dim: Input/output dimension
        hidden_dim: Hidden layer dimension (typically 4 * dim for standard transformers)
        dropout_rate: Dropout probability
        use_bias: Whether to use bias in linear layers
    """

    dim: int
    hidden_dim: int
    dropout_rate: float = 0.0
    use_bias: bool = False

    def setup(self):
        # SwiGLU requires two input projections: one for gating, one for values
        self.w1 = nn.Dense(
            self.hidden_dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.w2 = nn.Dense(
            self.dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.w3 = nn.Dense(
            self.hidden_dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )

        self.dropout = nn.Dropout(rate=self.dropout_rate)

    def __call__(self, x: jnp.ndarray, deterministic: bool = True) -> jnp.ndarray:
        """
        Apply feed-forward network with SwiGLU activation.

        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            deterministic: Whether to apply dropout (False during training)

        Returns:
            Output tensor of shape (batch, seq_len, dim)
        """
        # SwiGLU: Swish(W1 * x) ⊙ (W3 * x)
        x1 = self.w1(x)  # (batch, seq_len, hidden_dim)
        x3 = self.w3(x)  # (batch, seq_len, hidden_dim)

        # Apply Swish activation: x * sigmoid(x)
        x1_swish = jax.nn.swish(x1)

        # Element-wise multiplication (gating)
        hidden = x1_swish * x3

        # Apply dropout
        hidden = self.dropout(hidden, deterministic=deterministic)

        # Output projection
        output = self.w2(hidden)

        return output


class FeedForwardGELU(nn.Module):
    """
    Standard feed-forward network with GELU activation.

    This is an alternative to SwiGLU if simpler architecture is preferred.

    Attributes:
        dim: Input/output dimension
        hidden_dim: Hidden layer dimension
        dropout_rate: Dropout probability
        use_bias: Whether to use bias in linear layers
    """

    dim: int
    hidden_dim: int
    dropout_rate: float = 0.0
    use_bias: bool = False

    def setup(self):
        self.dense1 = nn.Dense(
            self.hidden_dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.dense2 = nn.Dense(
            self.dim,
            use_bias=self.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )

        self.dropout = nn.Dropout(rate=self.dropout_rate)

    def __call__(self, x: jnp.ndarray, deterministic: bool = True) -> jnp.ndarray:
        """
        Apply feed-forward network with GELU activation.

        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            deterministic: Whether to apply dropout (False during training)

        Returns:
            Output tensor of shape (batch, seq_len, dim)
        """
        x = self.dense1(x)
        x = jax.nn.gelu(x, approximate=False)
        x = self.dropout(x, deterministic=deterministic)
        x = self.dense2(x)

        return x
