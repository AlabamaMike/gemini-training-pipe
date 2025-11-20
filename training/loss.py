"""Loss functions for Gemini training."""

import jax
import jax.numpy as jnp
from typing import Tuple, Dict, Any
import optax


def cross_entropy_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    attention_mask: jnp.ndarray = None,
) -> jnp.ndarray:
    """
    Compute cross-entropy loss for next-token prediction.

    Args:
        logits: Model outputs of shape (batch, seq_len, vocab_size)
        labels: Target token IDs of shape (batch, seq_len)
        attention_mask: Mask for valid tokens of shape (batch, seq_len)

    Returns:
        Scalar loss value
    """
    # Shift logits and labels for next-token prediction
    # logits[:, :-1, :] predicts labels[:, 1:]
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    # Shift attention mask if provided
    if attention_mask is not None:
        shift_mask = attention_mask[:, 1:]
    else:
        shift_mask = jnp.ones_like(shift_labels, dtype=jnp.float32)

    # Compute cross-entropy loss
    # optax.softmax_cross_entropy_with_integer_labels expects logits and integer labels
    loss = optax.softmax_cross_entropy_with_integer_labels(
        shift_logits,
        shift_labels,
    )

    # Apply mask (zero out loss for padding tokens)
    loss = loss * shift_mask

    # Average loss over valid tokens
    num_valid_tokens = shift_mask.sum()
    total_loss = loss.sum() / (num_valid_tokens + 1e-8)

    return total_loss


def compute_metrics(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    attention_mask: jnp.ndarray = None,
) -> Dict[str, jnp.ndarray]:
    """
    Compute training metrics.

    Args:
        logits: Model outputs of shape (batch, seq_len, vocab_size)
        labels: Target token IDs of shape (batch, seq_len)
        attention_mask: Mask for valid tokens of shape (batch, seq_len)

    Returns:
        Dictionary of metrics
    """
    # Compute loss
    loss = cross_entropy_loss(logits, labels, attention_mask)

    # Shift for next-token prediction
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    if attention_mask is not None:
        shift_mask = attention_mask[:, 1:]
    else:
        shift_mask = jnp.ones_like(shift_labels, dtype=jnp.float32)

    # Compute accuracy
    predictions = jnp.argmax(shift_logits, axis=-1)
    correct = (predictions == shift_labels) * shift_mask
    accuracy = correct.sum() / (shift_mask.sum() + 1e-8)

    # Compute perplexity
    perplexity = jnp.exp(loss)

    return {
        'loss': loss,
        'accuracy': accuracy,
        'perplexity': perplexity,
    }


def compute_gradient_norm(grads: Dict[str, Any]) -> float:
    """
    Compute global gradient norm.

    Args:
        grads: Gradient tree

    Returns:
        Global gradient norm
    """
    # Flatten all gradients
    flat_grads = jax.tree_util.tree_leaves(grads)

    # Compute global norm
    global_norm = jnp.sqrt(
        sum([jnp.sum(g ** 2) for g in flat_grads])
    )

    return global_norm


def check_for_nan_inf(value: jnp.ndarray, name: str = "value") -> bool:
    """
    Check if a value contains NaN or Inf.

    Args:
        value: Value to check
        name: Name for logging

    Returns:
        True if value contains NaN or Inf
    """
    has_nan = jnp.any(jnp.isnan(value))
    has_inf = jnp.any(jnp.isinf(value))

    if has_nan or has_inf:
        print(f"WARNING: {name} contains NaN={has_nan}, Inf={has_inf}")
        return True

    return False
