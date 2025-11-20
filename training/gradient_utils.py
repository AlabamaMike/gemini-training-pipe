"""Gradient utilities for Gemini training."""

import jax
import jax.numpy as jnp
from typing import Callable, Tuple, Dict, Any
import logging


logger = logging.getLogger(__name__)


def compute_gradients(
    loss_fn: Callable,
    params: Dict[str, Any],
    *args,
    **kwargs,
) -> Tuple[jnp.ndarray, Dict[str, Any]]:
    """
    Compute gradients of loss function with respect to parameters.

    Args:
        loss_fn: Loss function that takes params as first argument
        params: Model parameters
        *args: Additional arguments for loss function
        **kwargs: Additional keyword arguments for loss function

    Returns:
        Tuple of (loss, gradients)
    """
    # Use jax.value_and_grad to compute both loss and gradients
    loss, grads = jax.value_and_grad(loss_fn)(params, *args, **kwargs)

    return loss, grads


def gradient_accumulation(
    grads_list: list,
    num_accumulation_steps: int,
) -> Dict[str, Any]:
    """
    Accumulate gradients over multiple steps.

    Args:
        grads_list: List of gradient dictionaries
        num_accumulation_steps: Number of accumulation steps

    Returns:
        Accumulated gradients (averaged)
    """
    # Average gradients
    accumulated_grads = jax.tree_map(
        lambda *gs: sum(gs) / num_accumulation_steps,
        *grads_list,
    )

    return accumulated_grads


def check_gradient_health(
    grads: Dict[str, Any],
    threshold: float = 1e5,
) -> bool:
    """
    Check if gradients are healthy (no NaN, Inf, or extreme values).

    Args:
        grads: Gradient tree
        threshold: Threshold for extreme values

    Returns:
        True if gradients are healthy
    """
    flat_grads = jax.tree_util.tree_leaves(grads)

    for i, g in enumerate(flat_grads):
        # Check for NaN
        if jnp.any(jnp.isnan(g)):
            logger.error(f"Gradient {i} contains NaN")
            return False

        # Check for Inf
        if jnp.any(jnp.isinf(g)):
            logger.error(f"Gradient {i} contains Inf")
            return False

        # Check for extreme values
        max_val = jnp.max(jnp.abs(g))
        if max_val > threshold:
            logger.warning(f"Gradient {i} has extreme value: {max_val}")

    return True


def compute_gradient_stats(grads: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute statistics about gradients for monitoring.

    Args:
        grads: Gradient tree

    Returns:
        Dictionary of gradient statistics
    """
    flat_grads = jax.tree_util.tree_leaves(grads)

    # Compute global norm
    global_norm = jnp.sqrt(sum([jnp.sum(g ** 2) for g in flat_grads]))

    # Compute mean and max absolute values
    all_grads = jnp.concatenate([g.flatten() for g in flat_grads])
    mean_abs = jnp.mean(jnp.abs(all_grads))
    max_abs = jnp.max(jnp.abs(all_grads))

    stats = {
        'gradient_norm': float(global_norm),
        'gradient_mean_abs': float(mean_abs),
        'gradient_max_abs': float(max_abs),
    }

    return stats


def apply_gradient_noise(
    grads: Dict[str, Any],
    noise_scale: float,
    rng: jax.random.PRNGKey,
) -> Dict[str, Any]:
    """
    Add noise to gradients for improved generalization.

    This is an optional technique that can help with training stability.

    Args:
        grads: Gradient tree
        noise_scale: Scale of noise to add
        rng: Random number generator key

    Returns:
        Noisy gradients
    """
    def add_noise(g, key):
        noise = jax.random.normal(key, g.shape) * noise_scale
        return g + noise

    # Generate keys for each gradient
    keys = jax.random.split(rng, len(jax.tree_util.tree_leaves(grads)))

    # Apply noise
    noisy_grads = jax.tree_map(
        add_noise,
        grads,
        jax.tree_unflatten(jax.tree_util.tree_structure(grads), keys),
    )

    return noisy_grads
