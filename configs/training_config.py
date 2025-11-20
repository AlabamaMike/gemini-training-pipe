"""Training configuration for Gemini."""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class OptimizerConfig:
    """Configuration for the optimizer."""

    # Optimizer type
    optimizer: str = "adamw"  # Options: "adam", "adamw", "sgd"

    # Learning rate
    learning_rate: float = 1e-4
    warmup_steps: int = 2000
    lr_schedule: str = "cosine"  # Options: "constant", "cosine", "linear"
    min_lr_ratio: float = 0.1  # Minimum LR as ratio of peak LR

    # AdamW parameters
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    weight_decay: float = 0.1

    # Gradient clipping
    max_grad_norm: float = 1.0
    clip_by_global_norm: bool = True


@dataclass
class TrainingConfig:
    """
    Configuration for training the Gemini model.

    This defines all hyperparameters for the training process.
    """

    # Training duration
    max_steps: int = 100000
    eval_every: int = 1000
    save_every: int = 5000
    log_every: int = 100

    # Batch configuration
    batch_size: int = 512  # Total batch size across all devices
    micro_batch_size: Optional[int] = None  # Batch size per device (for gradient accumulation)
    seq_len: int = 2048  # Sequence length for training

    # Optimizer configuration
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    # Mixed precision training
    use_mixed_precision: bool = True
    dtype: str = "bfloat16"  # Options: "float32", "bfloat16", "float16"

    # Random seed
    seed: int = 42

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    keep_n_checkpoints: int = 3
    save_optimizer_state: bool = True

    # Logging
    log_dir: str = "logs"
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None

    # Evaluation
    eval_batch_size: int = 64
    eval_steps: int = 100

    # Stability
    loss_spike_threshold: float = 10.0  # Threshold for detecting loss spikes
    enable_gradient_checkpointing: bool = False  # For memory efficiency

    # Distributed training (Phase 3+)
    data_parallel_size: int = 1
    model_parallel_size: int = 1
    pipeline_parallel_size: int = 1

    def __post_init__(self):
        """Validate configuration after initialization."""
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.max_steps > 0, "max_steps must be positive"
        assert 0.0 <= self.optimizer.learning_rate <= 1.0, "learning_rate must be in [0, 1]"
        assert self.seq_len > 0, "seq_len must be positive"

        # Set micro_batch_size if not specified
        if self.micro_batch_size is None:
            self.micro_batch_size = self.batch_size

    @property
    def gradient_accumulation_steps(self) -> int:
        """Calculate number of gradient accumulation steps."""
        return self.batch_size // self.micro_batch_size

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        import dataclasses
        return dataclasses.asdict(self)


def get_training_config(
    model_size: str = "medium",
    debug: bool = False,
) -> TrainingConfig:
    """
    Get a training configuration for the specified model size.

    Args:
        model_size: One of "small", "medium", "large", "ultra"
        debug: If True, use smaller values for quick testing

    Returns:
        TrainingConfig for the specified size
    """
    if debug:
        return TrainingConfig(
            max_steps=1000,
            eval_every=100,
            save_every=500,
            log_every=10,
            batch_size=16,
            seq_len=512,
        )

    # Base configurations for different model sizes
    configs = {
        "small": TrainingConfig(
            batch_size=512,
            seq_len=1024,
            optimizer=OptimizerConfig(learning_rate=3e-4),
        ),
        "medium": TrainingConfig(
            batch_size=512,
            seq_len=2048,
            optimizer=OptimizerConfig(learning_rate=1e-4),
        ),
        "large": TrainingConfig(
            batch_size=1024,
            seq_len=4096,
            optimizer=OptimizerConfig(learning_rate=5e-5),
        ),
        "ultra": TrainingConfig(
            batch_size=2048,
            seq_len=8192,
            optimizer=OptimizerConfig(learning_rate=3e-5),
        ),
    }

    if model_size not in configs:
        raise ValueError(
            f"Unknown model size: {model_size}. "
            f"Available sizes: {', '.join(configs.keys())}"
        )

    return configs[model_size]
