"""Metrics logging for Gemini training."""

import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import json
from collections import defaultdict


logger = logging.getLogger(__name__)


class MetricsLogger:
    """
    Logger for training metrics.

    Supports:
    - Console logging
    - JSON file logging
    - TensorBoard (optional)
    - W&B (optional, Phase 2+)
    """

    def __init__(
        self,
        log_dir: str,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize metrics logger.

        Args:
            log_dir: Directory for logs
            use_tensorboard: Whether to use TensorBoard
            use_wandb: Whether to use Weights & Biases
            wandb_config: W&B configuration
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.use_tensorboard = use_tensorboard
        self.use_wandb = use_wandb

        # Metrics accumulator
        self.metrics_history = defaultdict(list)

        # Timing
        self.step_start_time = None
        self.epoch_start_time = None

        # TensorBoard writer
        self.tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=str(self.log_dir))
                logger.info("TensorBoard logging enabled")
            except ImportError:
                logger.warning("TensorBoard not available. Install pytorch to enable.")
                self.use_tensorboard = False

        # W&B
        if use_wandb:
            try:
                import wandb
                wandb.init(**wandb_config)
                logger.info("W&B logging enabled")
            except ImportError:
                logger.warning("W&B not available. Install wandb to enable.")
                self.use_wandb = False

        # JSON log file
        self.json_log_path = self.log_dir / "metrics.jsonl"

    def log_metrics(
        self,
        step: int,
        metrics: Dict[str, Any],
        prefix: str = "train",
    ):
        """
        Log metrics for a training step.

        Args:
            step: Training step
            metrics: Dictionary of metrics
            prefix: Prefix for metric names (e.g., 'train', 'eval')
        """
        # Add prefix to metric names
        prefixed_metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}

        # Store in history
        for name, value in prefixed_metrics.items():
            self.metrics_history[name].append(value)

        # Log to console
        metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        logger.info(f"Step {step} - {prefix} - {metrics_str}")

        # Log to TensorBoard
        if self.tb_writer is not None:
            for name, value in prefixed_metrics.items():
                self.tb_writer.add_scalar(name, value, step)
            self.tb_writer.flush()

        # Log to W&B
        if self.use_wandb:
            import wandb
            wandb.log({**prefixed_metrics, "step": step})

        # Log to JSON file
        log_entry = {
            "step": step,
            "prefix": prefix,
            "metrics": metrics,
            "timestamp": time.time(),
        }
        with open(self.json_log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

    def start_step(self):
        """Mark the start of a training step for timing."""
        self.step_start_time = time.time()

    def end_step(self, step: int, num_tokens: int = None):
        """
        Mark the end of a training step and log timing metrics.

        Args:
            step: Training step
            num_tokens: Number of tokens processed (for throughput calculation)
        """
        if self.step_start_time is None:
            return

        step_time = time.time() - self.step_start_time

        metrics = {"step_time": step_time}

        if num_tokens is not None:
            tokens_per_sec = num_tokens / step_time
            metrics["tokens_per_second"] = tokens_per_sec

        self.log_metrics(step, metrics, prefix="timing")

        self.step_start_time = None

    def start_epoch(self):
        """Mark the start of an epoch for timing."""
        self.epoch_start_time = time.time()

    def end_epoch(self, epoch: int, num_steps: int):
        """
        Mark the end of an epoch and log timing metrics.

        Args:
            epoch: Epoch number
            num_steps: Number of steps in epoch
        """
        if self.epoch_start_time is None:
            return

        epoch_time = time.time() - self.epoch_start_time

        metrics = {
            "epoch_time": epoch_time,
            "steps_per_second": num_steps / epoch_time,
        }

        logger.info(f"Epoch {epoch} completed in {epoch_time:.2f}s")

        self.epoch_start_time = None

    def log_hyperparameters(self, config: Dict[str, Any]):
        """
        Log hyperparameters.

        Args:
            config: Configuration dictionary
        """
        # Log to console
        logger.info("Hyperparameters:")
        for key, value in config.items():
            logger.info(f"  {key}: {value}")

        # Log to TensorBoard
        if self.tb_writer is not None:
            # Convert nested dicts to flat structure
            flat_config = self._flatten_dict(config)
            self.tb_writer.add_hparams(flat_config, {})

        # Log to W&B
        if self.use_wandb:
            import wandb
            wandb.config.update(config)

        # Log to JSON file
        config_path = self.log_dir / "hyperparameters.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    def _flatten_dict(
        self,
        d: Dict[str, Any],
        parent_key: str = "",
        sep: str = ".",
    ) -> Dict[str, Any]:
        """
        Flatten a nested dictionary.

        Args:
            d: Dictionary to flatten
            parent_key: Parent key prefix
            sep: Separator for keys

        Returns:
            Flattened dictionary
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                # Convert to JSON-serializable type
                if hasattr(v, 'item'):
                    v = v.item()
                elif not isinstance(v, (int, float, str, bool)):
                    v = str(v)
                items.append((new_key, v))
        return dict(items)

    def close(self):
        """Close all loggers."""
        if self.tb_writer is not None:
            self.tb_writer.close()

        if self.use_wandb:
            import wandb
            wandb.finish()

        logger.info("Metrics logger closed")
