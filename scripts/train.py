"""Main training script for Gemini model."""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import jax
import jax.numpy as jnp

from configs.model_config import get_model_config
from configs.training_config import get_training_config
from configs.data_config import get_data_config, TokenizerConfig
from models.gemini_model import GeminiModel
from data.tokenizer.tokenizer_utils import create_tokenizer
from data.pipeline.data_loader import create_data_loader
from training.optimizer import create_optimizer, create_learning_rate_schedule
from training.trainer import Trainer
from reliability.checkpoint_manager import CheckpointManager
from monitoring.metrics_logger import MetricsLogger


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Gemini model")

    # Model configuration
    parser.add_argument(
        "--model-size",
        type=str,
        default="small",
        choices=["small", "medium", "large", "ultra"],
        help="Model size",
    )

    # Data configuration
    parser.add_argument(
        "--train-data",
        type=str,
        nargs="+",
        required=True,
        help="Training data paths",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        nargs="+",
        help="Validation data paths",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        required=True,
        help="Path to trained tokenizer model",
    )

    # Training configuration
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size (overrides config)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Maximum training steps (overrides config)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate (overrides config)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        help="Warmup steps (overrides config)",
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        help="Resume training from checkpoint path",
    )

    # Logging
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Log directory",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        help="Log every N steps (overrides config)",
    )

    # Other
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode with smaller configs",
    )

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    logger.info("=" * 80)
    logger.info("Gemini Training - Phase 1: Text-Only Foundation")
    logger.info("=" * 80)

    # Load configurations
    logger.info(f"Loading configurations for model size: {args.model_size}")
    model_config = get_model_config(args.model_size)
    training_config = get_training_config(args.model_size, debug=args.debug)
    data_config = get_data_config(args.model_size, debug=args.debug)

    # Override training config with command line arguments
    if args.batch_size:
        training_config.batch_size = args.batch_size
    if args.max_steps:
        training_config.max_steps = args.max_steps
    if args.learning_rate:
        training_config.optimizer.learning_rate = args.learning_rate
    if args.warmup_steps:
        training_config.optimizer.warmup_steps = args.warmup_steps
    if args.log_every:
        training_config.log_every = args.log_every

    training_config.checkpoint_dir = args.checkpoint_dir
    training_config.log_dir = args.log_dir
    training_config.seed = args.seed

    # Set random seed
    rng = jax.random.PRNGKey(args.seed)

    # Create tokenizer
    logger.info(f"Loading tokenizer from {args.tokenizer_path}")
    tokenizer_config = TokenizerConfig(
        vocab_size=model_config.vocab_size,
        model_path=args.tokenizer_path,
    )
    tokenizer = create_tokenizer(tokenizer_config)

    # Create data loaders
    logger.info("Creating data loaders")
    train_loader = create_data_loader(
        data_paths=args.train_data,
        tokenizer=tokenizer,
        batch_size=training_config.batch_size,
        max_seq_len=model_config.max_seq_len,
        shuffle=True,
        seed=args.seed,
    )

    val_loader = None
    if args.val_data:
        val_loader = create_data_loader(
            data_paths=args.val_data,
            tokenizer=tokenizer,
            batch_size=training_config.eval_batch_size,
            max_seq_len=model_config.max_seq_len,
            shuffle=False,
            seed=args.seed,
        )

    # Create model
    logger.info("Creating model")
    model = GeminiModel(
        vocab_size=model_config.vocab_size,
        dim=model_config.dim,
        n_layers=model_config.n_layers,
        n_heads=model_config.n_heads,
        n_kv_heads=model_config.n_kv_heads,
        hidden_dim=model_config.hidden_dim,
        max_seq_len=model_config.max_seq_len,
        dropout_rate=model_config.dropout_rate,
        use_bias=model_config.use_bias,
        rope_theta=model_config.rope_theta,
    )

    # Create optimizer and learning rate schedule
    logger.info("Creating optimizer")
    # Estimate steps per epoch (simplified)
    steps_per_epoch = 1000  # Will be adjusted in production
    num_epochs = training_config.max_steps // steps_per_epoch

    lr_schedule = create_learning_rate_schedule(
        config=training_config.optimizer,
        steps_per_epoch=steps_per_epoch,
        num_epochs=num_epochs,
    )

    optimizer = create_optimizer(
        config=training_config.optimizer,
        learning_rate_schedule=lr_schedule,
    )

    # Create checkpoint manager
    logger.info("Creating checkpoint manager")
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=training_config.checkpoint_dir,
        max_to_keep=training_config.keep_n_checkpoints,
        save_optimizer_state=training_config.save_optimizer_state,
    )

    # Create metrics logger
    logger.info("Creating metrics logger")
    metrics_logger = MetricsLogger(
        log_dir=training_config.log_dir,
        use_tensorboard=training_config.use_tensorboard,
        use_wandb=training_config.use_wandb,
        wandb_config={
            "project": training_config.wandb_project,
            "entity": training_config.wandb_entity,
            "config": training_config.to_dict(),
        } if training_config.use_wandb else None,
    )

    # Log hyperparameters
    hyperparameters = {
        "model": vars(model_config),
        "training": training_config.to_dict(),
    }
    metrics_logger.log_hyperparameters(hyperparameters)

    # Create trainer
    logger.info("Creating trainer")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        lr_schedule=lr_schedule,
        config=training_config,
        checkpoint_manager=checkpoint_manager,
        metrics_logger=metrics_logger,
    )

    # Initialize training state
    trainer.initialize(rng)

    # Resume from checkpoint if specified
    if args.resume_from:
        trainer.load_checkpoint(args.resume_from)

    # Start training
    logger.info("Starting training...")
    logger.info(f"Max steps: {training_config.max_steps}")
    logger.info(f"Batch size: {training_config.batch_size}")
    logger.info(f"Sequence length: {model_config.max_seq_len}")
    logger.info("=" * 80)

    try:
        trainer.train(num_steps=training_config.max_steps)
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        # Save checkpoint before exiting
        trainer.save_checkpoint(trainer.train_state.step)
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise
    finally:
        # Close loggers
        metrics_logger.close()

    logger.info("=" * 80)
    logger.info("Training completed successfully!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
