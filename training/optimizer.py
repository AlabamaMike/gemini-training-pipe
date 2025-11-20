"""Optimizer and learning rate scheduler for Gemini training."""

import jax
import jax.numpy as jnp
import optax
from typing import Any, Dict, Tuple, Callable
import logging

from configs.training_config import OptimizerConfig


logger = logging.getLogger(__name__)


def create_learning_rate_schedule(
    config: OptimizerConfig,
    steps_per_epoch: int,
    num_epochs: int,
) -> optax.Schedule:
    """
    Create learning rate schedule with warmup and decay.

    Args:
        config: Optimizer configuration
        steps_per_epoch: Number of training steps per epoch
        num_epochs: Total number of epochs

    Returns:
        Optax learning rate schedule
    """
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = config.warmup_steps
    peak_lr = config.learning_rate

    if config.lr_schedule == "constant":
        # Constant learning rate after warmup
        schedule = optax.warmup_constant_schedule(
            init_value=0.0,
            peak_value=peak_lr,
            warmup_steps=warmup_steps,
        )

    elif config.lr_schedule == "cosine":
        # Cosine decay after warmup
        min_lr = peak_lr * config.min_lr_ratio
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=peak_lr,
            warmup_steps=warmup_steps,
            decay_steps=total_steps - warmup_steps,
            end_value=min_lr,
        )

    elif config.lr_schedule == "linear":
        # Linear decay after warmup
        min_lr = peak_lr * config.min_lr_ratio
        schedule = optax.warmup_linear_schedule(
            init_value=0.0,
            peak_value=peak_lr,
            warmup_steps=warmup_steps,
            end_value=min_lr,
            transition_steps=total_steps - warmup_steps,
        )

    else:
        raise ValueError(f"Unknown learning rate schedule: {config.lr_schedule}")

    return schedule


def create_optimizer(
    config: OptimizerConfig,
    learning_rate_schedule: optax.Schedule,
) -> optax.GradientTransformation:
    """
    Create optimizer with gradient clipping and optional weight decay.

    Args:
        config: Optimizer configuration
        learning_rate_schedule: Learning rate schedule

    Returns:
        Optax optimizer (gradient transformation)
    """
    # Create base optimizer
    if config.optimizer == "adam":
        optimizer = optax.adam(
            learning_rate=learning_rate_schedule,
            b1=config.beta1,
            b2=config.beta2,
            eps=config.epsilon,
        )
    elif config.optimizer == "adamw":
        optimizer = optax.adamw(
            learning_rate=learning_rate_schedule,
            b1=config.beta1,
            b2=config.beta2,
            eps=config.epsilon,
            weight_decay=config.weight_decay,
        )
    elif config.optimizer == "sgd":
        optimizer = optax.sgd(
            learning_rate=learning_rate_schedule,
            momentum=config.beta1,  # Use beta1 as momentum
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")

    # Add gradient clipping
    if config.clip_by_global_norm:
        optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optimizer,
        )
    else:
        optimizer = optax.chain(
            optax.clip(config.max_grad_norm),
            optimizer,
        )

    return optimizer


class TrainState:
    """
    Training state that holds model parameters, optimizer state, and step counter.

    This is a simplified version. In production, you might use `flax.training.train_state.TrainState`.
    """

    def __init__(
        self,
        params: Dict[str, Any],
        opt_state: optax.OptState,
        step: int = 0,
        rng: jax.random.PRNGKey = None,
    ):
        """
        Initialize training state.

        Args:
            params: Model parameters
            opt_state: Optimizer state
            step: Current training step
            rng: Random number generator key
        """
        self.params = params
        self.opt_state = opt_state
        self.step = step
        self.rng = rng or jax.random.PRNGKey(0)

    def apply_gradients(
        self,
        grads: Dict[str, Any],
        optimizer: optax.GradientTransformation,
    ) -> 'TrainState':
        """
        Apply gradients to update parameters.

        Args:
            grads: Gradients
            optimizer: Optimizer

        Returns:
            Updated training state
        """
        # Update parameters using optimizer
        updates, new_opt_state = optimizer.update(grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)

        return TrainState(
            params=new_params,
            opt_state=new_opt_state,
            step=self.step + 1,
            rng=self.rng,
        )

    def replace(self, **kwargs) -> 'TrainState':
        """
        Create a new TrainState with updated fields.

        Args:
            **kwargs: Fields to update

        Returns:
            New TrainState
        """
        params = kwargs.get('params', self.params)
        opt_state = kwargs.get('opt_state', self.opt_state)
        step = kwargs.get('step', self.step)
        rng = kwargs.get('rng', self.rng)

        return TrainState(
            params=params,
            opt_state=opt_state,
            step=step,
            rng=rng,
        )


def create_train_state(
    model,
    rng: jax.random.PRNGKey,
    input_shape: Tuple[int, int],
    optimizer: optax.GradientTransformation,
) -> TrainState:
    """
    Create initial training state.

    Args:
        model: Flax model
        rng: Random number generator key
        input_shape: Shape of input (batch_size, seq_len)
        optimizer: Optimizer

    Returns:
        Initial training state
    """
    # Initialize model parameters
    rng, init_rng = jax.random.split(rng)
    variables = model.init(
        init_rng,
        jnp.ones(input_shape, dtype=jnp.int32),
        deterministic=True,
    )
    params = variables['params']

    # Initialize optimizer state
    opt_state = optimizer.init(params)

    # Create training state
    train_state = TrainState(
        params=params,
        opt_state=opt_state,
        step=0,
        rng=rng,
    )

    # Log parameter count
    param_count = sum(p.size for p in jax.tree_util.tree_leaves(params))
    logger.info(f"Model initialized with {param_count:,} parameters")

    return train_state


def get_learning_rate(train_state: TrainState, schedule: optax.Schedule) -> float:
    """
    Get current learning rate from schedule.

    Args:
        train_state: Training state
        schedule: Learning rate schedule

    Returns:
        Current learning rate
    """
    return float(schedule(train_state.step))
