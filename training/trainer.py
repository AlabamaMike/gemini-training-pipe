"""Main training loop for Gemini model."""

import jax
import jax.numpy as jnp
import optax
from typing import Dict, Any, Optional
import logging
from functools import partial

from models.gemini_model import GeminiModel
from training.optimizer import create_train_state, get_learning_rate
from training.loss import cross_entropy_loss, compute_metrics
from training.gradient_utils import check_gradient_health, compute_gradient_stats
from reliability.checkpoint_manager import CheckpointManager
from monitoring.metrics_logger import MetricsLogger
from configs.training_config import TrainingConfig


logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer for Gemini model.

    Handles the main training loop, evaluation, checkpointing, and logging.
    """

    def __init__(
        self,
        model: GeminiModel,
        train_loader,
        val_loader,
        optimizer: optax.GradientTransformation,
        lr_schedule: optax.Schedule,
        config: TrainingConfig,
        checkpoint_manager: CheckpointManager,
        metrics_logger: MetricsLogger,
    ):
        """
        Initialize the trainer.

        Args:
            model: Gemini model
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            lr_schedule: Learning rate schedule
            config: Training configuration
            checkpoint_manager: Checkpoint manager
            metrics_logger: Metrics logger
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.lr_schedule = lr_schedule
        self.config = config
        self.checkpoint_manager = checkpoint_manager
        self.metrics_logger = metrics_logger

        # Training state
        self.train_state = None

        # JIT-compiled functions
        self.train_step_fn = jax.jit(self._train_step)
        self.eval_step_fn = jax.jit(self._eval_step)

    def initialize(self, rng: jax.random.PRNGKey):
        """
        Initialize training state.

        Args:
            rng: Random number generator key
        """
        logger.info("Initializing training state...")

        # Create initial training state
        input_shape = (self.config.batch_size, self.config.seq_len)
        self.train_state = create_train_state(
            model=self.model,
            rng=rng,
            input_shape=input_shape,
            optimizer=self.optimizer,
        )

        logger.info("Training state initialized")

    def _train_step(self, train_state, batch: Dict[str, jnp.ndarray]):
        """
        Single training step.

        Args:
            train_state: Training state
            batch: Batch of data

        Returns:
            Updated train_state, loss, and metrics
        """
        def loss_fn(params):
            # Forward pass
            logits = self.model.apply(
                {"params": params},
                batch["input_ids"],
                mask=None,
                deterministic=False,
            )

            # Compute loss
            loss = cross_entropy_loss(
                logits=logits,
                labels=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
            )

            return loss, logits

        # Compute loss and gradients
        (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            train_state.params
        )

        # Update parameters
        new_train_state = train_state.apply_gradients(grads, self.optimizer)

        # Compute metrics
        metrics = compute_metrics(
            logits=logits,
            labels=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
        )

        # Add gradient stats
        grad_stats = compute_gradient_stats(grads)
        metrics.update(grad_stats)

        return new_train_state, metrics

    def _eval_step(self, params, batch: Dict[str, jnp.ndarray]):
        """
        Single evaluation step.

        Args:
            params: Model parameters
            batch: Batch of data

        Returns:
            Metrics dictionary
        """
        # Forward pass
        logits = self.model.apply(
            {"params": params},
            batch["input_ids"],
            mask=None,
            deterministic=True,
        )

        # Compute metrics
        metrics = compute_metrics(
            logits=logits,
            labels=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
        )

        return metrics

    def train(self, num_steps: Optional[int] = None):
        """
        Run training loop.

        Args:
            num_steps: Number of training steps (uses config if None)
        """
        if num_steps is None:
            num_steps = self.config.max_steps

        logger.info(f"Starting training for {num_steps} steps")

        if self.train_state is None:
            raise ValueError("Training state not initialized. Call initialize() first.")

        # Training loop
        step = self.train_state.step

        while step < num_steps:
            for batch in self.train_loader:
                if step >= num_steps:
                    break

                # Training step
                self.metrics_logger.start_step()

                self.train_state, metrics = self.train_step_fn(
                    self.train_state, batch
                )

                # Convert metrics to Python floats
                metrics = {k: float(v) for k, v in metrics.items()}

                # Add learning rate
                metrics["learning_rate"] = get_learning_rate(
                    self.train_state, self.lr_schedule
                )

                # Log metrics
                if step % self.config.log_every == 0:
                    self.metrics_logger.log_metrics(step, metrics, prefix="train")

                # Calculate tokens per second
                num_tokens = batch["input_ids"].size
                self.metrics_logger.end_step(step, num_tokens)

                # Evaluate
                if step % self.config.eval_every == 0 and step > 0:
                    self.evaluate(step)

                # Save checkpoint
                if step % self.config.save_every == 0 and step > 0:
                    self.save_checkpoint(step)

                step += 1
                self.train_state = self.train_state.replace(step=step)

        logger.info("Training completed")

    def evaluate(self, step: int):
        """
        Run evaluation.

        Args:
            step: Current training step
        """
        logger.info(f"Running evaluation at step {step}")

        eval_metrics_list = []

        # Evaluation loop
        num_eval_batches = 0
        for batch in self.val_loader:
            if num_eval_batches >= self.config.eval_steps:
                break

            metrics = self.eval_step_fn(self.train_state.params, batch)

            # Convert to Python floats
            metrics = {k: float(v) for k, v in metrics.items()}
            eval_metrics_list.append(metrics)

            num_eval_batches += 1

        if not eval_metrics_list:
            logger.warning("No evaluation batches available")
            return

        # Average metrics
        avg_metrics = {}
        for key in eval_metrics_list[0].keys():
            avg_metrics[key] = sum(m[key] for m in eval_metrics_list) / len(
                eval_metrics_list
            )

        # Log evaluation metrics
        self.metrics_logger.log_metrics(step, avg_metrics, prefix="eval")

        logger.info(f"Evaluation completed: {avg_metrics}")

    def save_checkpoint(self, step: int):
        """
        Save a checkpoint.

        Args:
            step: Training step
        """
        logger.info(f"Saving checkpoint at step {step}")

        metadata = {
            "step": step,
            "learning_rate": get_learning_rate(self.train_state, self.lr_schedule),
        }

        self.checkpoint_manager.save_checkpoint(
            step=step,
            params=self.train_state.params,
            opt_state=self.train_state.opt_state if self.config.save_optimizer_state else None,
            metadata=metadata,
        )

    def load_checkpoint(self, checkpoint_path: Optional[str] = None):
        """
        Load a checkpoint to resume training.

        Args:
            checkpoint_path: Path to checkpoint (loads latest if None)
        """
        logger.info("Loading checkpoint...")

        checkpoint_data = self.checkpoint_manager.load_checkpoint(checkpoint_path)

        # Update training state
        self.train_state = self.train_state.replace(
            params=checkpoint_data["params"],
            opt_state=checkpoint_data.get("opt_state", self.train_state.opt_state),
            step=checkpoint_data["metadata"].get("step", 0),
        )

        logger.info(
            f"Checkpoint loaded. Resuming from step {self.train_state.step}"
        )
