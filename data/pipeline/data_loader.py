"""Data loader for Gemini training (Phase 1: Text-only)."""

import json
import logging
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional, Tuple
import numpy as np
import jax.numpy as jnp

from data.tokenizer.tokenizer_utils import GeminiTokenizer
from data.preprocessing.text_preprocessing import TextPreprocessor


logger = logging.getLogger(__name__)


class TextDataset:
    """
    Dataset class for loading and processing text data.

    Supports multiple data formats: JSONL, text files, etc.
    """

    def __init__(
        self,
        data_paths: List[str],
        tokenizer: GeminiTokenizer,
        max_seq_len: int = 2048,
        preprocessor: Optional[TextPreprocessor] = None,
        shuffle: bool = True,
        seed: int = 42,
    ):
        """
        Initialize the dataset.

        Args:
            data_paths: List of paths to data files
            tokenizer: Tokenizer for encoding text
            max_seq_len: Maximum sequence length
            preprocessor: Text preprocessor
            shuffle: Whether to shuffle data
            seed: Random seed
        """
        self.data_paths = data_paths
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.preprocessor = preprocessor or TextPreprocessor()
        self.shuffle = shuffle
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def _read_jsonl(self, file_path: str) -> Iterator[str]:
        """
        Read a JSONL file and yield text.

        Expected format: {"text": "..."}

        Args:
            file_path: Path to JSONL file

        Yields:
            Text strings
        """
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line)
                        text = data.get("text", "")
                        if text:
                            yield text
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse line: {line[:100]}")
                        continue

    def _read_text(self, file_path: str) -> Iterator[str]:
        """
        Read a plain text file.

        Args:
            file_path: Path to text file

        Yields:
            Text strings (one per line or paragraph)
        """
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line.strip()

    def _load_examples(self) -> List[str]:
        """
        Load all text examples from data files.

        Returns:
            List of text strings
        """
        examples = []

        for path in self.data_paths:
            file_path = Path(path)

            if not file_path.exists():
                logger.warning(f"File not found: {path}")
                continue

            logger.info(f"Loading data from {path}")

            if file_path.suffix == ".jsonl":
                examples.extend(self._read_jsonl(str(file_path)))
            else:
                examples.extend(self._read_text(str(file_path)))

        logger.info(f"Loaded {len(examples)} examples")
        return examples

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """
        Iterate over dataset examples.

        Yields:
            Dictionary with 'input_ids' and 'attention_mask'
        """
        # Load examples
        examples = self._load_examples()

        # Shuffle if requested
        if self.shuffle:
            self.rng.shuffle(examples)

        # Process and yield examples
        for text in examples:
            # Preprocess text
            processed_text = self.preprocessor.preprocess(text)
            if processed_text is None:
                continue

            # Tokenize
            token_ids = self.tokenizer.encode(
                processed_text,
                add_bos=True,
                add_eos=True,
            )

            # Truncate if necessary
            if len(token_ids) > self.max_seq_len:
                token_ids = token_ids[: self.max_seq_len]

            # Create attention mask (1 for valid tokens, 0 for padding)
            attention_mask = [1] * len(token_ids)

            yield {
                "input_ids": token_ids,
                "attention_mask": attention_mask,
                "length": len(token_ids),
            }


class DataLoader:
    """
    Data loader that creates batches for training.

    Handles padding and batching of variable-length sequences.
    """

    def __init__(
        self,
        dataset: TextDataset,
        batch_size: int,
        pad_token_id: int = 0,
        drop_last: bool = False,
    ):
        """
        Initialize the data loader.

        Args:
            dataset: Dataset to load from
            batch_size: Batch size
            pad_token_id: Token ID for padding
            drop_last: Whether to drop the last incomplete batch
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.pad_token_id = pad_token_id
        self.drop_last = drop_last

    def _pad_sequences(
        self,
        sequences: List[List[int]],
        max_len: Optional[int] = None,
    ) -> np.ndarray:
        """
        Pad sequences to the same length.

        Args:
            sequences: List of token ID sequences
            max_len: Maximum length (uses longest sequence if None)

        Returns:
            Padded array of shape (batch_size, max_len)
        """
        if max_len is None:
            max_len = max(len(seq) for seq in sequences)

        padded = np.full(
            (len(sequences), max_len),
            self.pad_token_id,
            dtype=np.int32,
        )

        for i, seq in enumerate(sequences):
            padded[i, : len(seq)] = seq

        return padded

    def __iter__(self) -> Iterator[Dict[str, jnp.ndarray]]:
        """
        Iterate over batches.

        Yields:
            Dictionary with 'input_ids' and 'attention_mask' arrays
        """
        batch_examples = []

        for example in self.dataset:
            batch_examples.append(example)

            if len(batch_examples) == self.batch_size:
                # Create batch
                yield self._create_batch(batch_examples)
                batch_examples = []

        # Handle remaining examples
        if batch_examples and not self.drop_last:
            yield self._create_batch(batch_examples)

    def _create_batch(self, examples: List[Dict[str, Any]]) -> Dict[str, jnp.ndarray]:
        """
        Create a batch from examples.

        Args:
            examples: List of examples

        Returns:
            Batch dictionary with JAX arrays
        """
        input_ids = [ex["input_ids"] for ex in examples]
        attention_masks = [ex["attention_mask"] for ex in examples]

        # Pad sequences
        input_ids_padded = self._pad_sequences(input_ids)
        attention_masks_padded = self._pad_sequences(attention_masks)

        # Convert to JAX arrays
        batch = {
            "input_ids": jnp.array(input_ids_padded),
            "attention_mask": jnp.array(attention_masks_padded),
        }

        return batch


def create_data_loader(
    data_paths: List[str],
    tokenizer: GeminiTokenizer,
    batch_size: int,
    max_seq_len: int = 2048,
    shuffle: bool = True,
    seed: int = 42,
    **kwargs,
) -> DataLoader:
    """
    Create a data loader from data paths.

    Args:
        data_paths: List of data file paths
        tokenizer: Tokenizer
        batch_size: Batch size
        max_seq_len: Maximum sequence length
        shuffle: Whether to shuffle data
        seed: Random seed
        **kwargs: Additional arguments for TextDataset

    Returns:
        DataLoader instance
    """
    # Create preprocessor
    preprocessor = TextPreprocessor(
        min_length=kwargs.get("min_length", 10),
        enable_quality_filter=kwargs.get("enable_quality_filter", True),
    )

    # Create dataset
    dataset = TextDataset(
        data_paths=data_paths,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        preprocessor=preprocessor,
        shuffle=shuffle,
        seed=seed,
    )

    # Create data loader
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        pad_token_id=tokenizer.pad_id,
        drop_last=kwargs.get("drop_last", False),
    )

    return data_loader
