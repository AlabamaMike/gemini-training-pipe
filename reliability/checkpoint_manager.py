"""Checkpoint manager for saving and loading training state."""

import os
import pickle
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, List
import jax
import jax.numpy as jnp


logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Manager for saving and loading training checkpoints.

    Handles:
    - Saving model parameters and optimizer state
    - Loading checkpoints for resuming training
    - Managing multiple checkpoints (keeping only N most recent)
    - Checkpoint metadata and versioning
    """

    def __init__(
        self,
        checkpoint_dir: str,
        max_to_keep: int = 3,
        save_optimizer_state: bool = True,
    ):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
            max_to_keep: Maximum number of checkpoints to keep
            save_optimizer_state: Whether to save optimizer state
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_to_keep = max_to_keep
        self.save_optimizer_state = save_optimizer_state

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Checkpoint manager initialized at {self.checkpoint_dir}")

    def save_checkpoint(
        self,
        step: int,
        params: Dict[str, Any],
        opt_state: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Save a checkpoint.

        Args:
            step: Training step number
            params: Model parameters
            opt_state: Optimizer state (optional)
            metadata: Additional metadata to save

        Returns:
            Path to saved checkpoint
        """
        checkpoint_name = f"checkpoint_{step}"
        checkpoint_path = self.checkpoint_dir / checkpoint_name

        # Create checkpoint directory
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving checkpoint at step {step} to {checkpoint_path}")

        # Save parameters
        params_path = checkpoint_path / "params.pkl"
        with open(params_path, "wb") as f:
            pickle.dump(params, f)

        # Save optimizer state if requested
        if self.save_optimizer_state and opt_state is not None:
            opt_state_path = checkpoint_path / "opt_state.pkl"
            with open(opt_state_path, "wb") as f:
                pickle.dump(opt_state, f)

        # Save metadata
        if metadata is None:
            metadata = {}

        metadata.update({
            "step": step,
            "checkpoint_path": str(checkpoint_path),
        })

        metadata_path = checkpoint_path / "metadata.json"
        with open(metadata_path, "w") as f:
            # Convert JAX arrays to Python types
            metadata_serializable = self._make_serializable(metadata)
            json.dump(metadata_serializable, f, indent=2)

        logger.info(f"Checkpoint saved successfully")

        # Clean up old checkpoints
        self._cleanup_old_checkpoints()

        return str(checkpoint_path)

    def load_checkpoint(
        self,
        checkpoint_path: Optional[str] = None,
        step: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint directory (if None, loads latest)
            step: Training step to load (if None and checkpoint_path is None, loads latest)

        Returns:
            Dictionary containing 'params', 'opt_state' (if saved), and 'metadata'
        """
        # Determine checkpoint path
        if checkpoint_path is None:
            if step is not None:
                checkpoint_path = self.checkpoint_dir / f"checkpoint_{step}"
            else:
                checkpoint_path = self._get_latest_checkpoint()

        if checkpoint_path is None:
            raise ValueError("No checkpoint found")

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise ValueError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading checkpoint from {checkpoint_path}")

        # Load parameters
        params_path = checkpoint_path / "params.pkl"
        with open(params_path, "rb") as f:
            params = pickle.load(f)

        # Load optimizer state if it exists
        opt_state = None
        opt_state_path = checkpoint_path / "opt_state.pkl"
        if opt_state_path.exists():
            with open(opt_state_path, "rb") as f:
                opt_state = pickle.load(f)

        # Load metadata
        metadata = {}
        metadata_path = checkpoint_path / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

        logger.info(f"Checkpoint loaded successfully (step {metadata.get('step', 'unknown')})")

        return {
            "params": params,
            "opt_state": opt_state,
            "metadata": metadata,
        }

    def _get_latest_checkpoint(self) -> Optional[Path]:
        """
        Get the latest checkpoint.

        Returns:
            Path to latest checkpoint or None if no checkpoints exist
        """
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_*"))

        if not checkpoints:
            return None

        # Sort by step number
        checkpoints.sort(key=lambda p: int(p.name.split("_")[1]))

        return checkpoints[-1]

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints, keeping only max_to_keep most recent."""
        if self.max_to_keep <= 0:
            return

        checkpoints = list(self.checkpoint_dir.glob("checkpoint_*"))

        if len(checkpoints) <= self.max_to_keep:
            return

        # Sort by step number
        checkpoints.sort(key=lambda p: int(p.name.split("_")[1]))

        # Remove oldest checkpoints
        checkpoints_to_remove = checkpoints[: -self.max_to_keep]

        for checkpoint_path in checkpoints_to_remove:
            logger.info(f"Removing old checkpoint: {checkpoint_path}")
            self._remove_directory(checkpoint_path)

    def _remove_directory(self, path: Path):
        """Recursively remove a directory."""
        import shutil
        shutil.rmtree(path)

    def _make_serializable(self, obj: Any) -> Any:
        """Convert JAX arrays and non-serializable objects to JSON-serializable types."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, jnp.ndarray):
            return float(obj) if obj.size == 1 else obj.tolist()
        elif hasattr(obj, 'item'):  # numpy scalar
            return obj.item()
        else:
            return obj

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """
        List all available checkpoints with their metadata.

        Returns:
            List of checkpoint information dictionaries
        """
        checkpoints = []
        checkpoint_dirs = sorted(
            self.checkpoint_dir.glob("checkpoint_*"),
            key=lambda p: int(p.name.split("_")[1]),
        )

        for checkpoint_path in checkpoint_dirs:
            metadata_path = checkpoint_path / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
            else:
                metadata = {"step": int(checkpoint_path.name.split("_")[1])}

            checkpoints.append({
                "path": str(checkpoint_path),
                "metadata": metadata,
            })

        return checkpoints

    def checkpoint_exists(self, step: int) -> bool:
        """
        Check if a checkpoint exists for a given step.

        Args:
            step: Training step

        Returns:
            True if checkpoint exists
        """
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{step}"
        return checkpoint_path.exists()
