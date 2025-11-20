"""Tokenizer utilities for Gemini (SentencePiece integration)."""

import os
from typing import List, Optional, Union
import sentencepiece as spm
import logging

from configs.data_config import TokenizerConfig


logger = logging.getLogger(__name__)


class GeminiTokenizer:
    """
    Wrapper around SentencePiece tokenizer for Gemini model.

    This provides a unified interface for tokenization with special tokens
    for multimodal inputs (to be used in Phase 2+).
    """

    def __init__(self, config: TokenizerConfig):
        """
        Initialize the tokenizer.

        Args:
            config: Tokenizer configuration
        """
        self.config = config
        self.sp_model = None

        if config.model_path and os.path.exists(config.model_path):
            self.load(config.model_path)

        # Special token IDs (will be set after loading model)
        self.bos_id: Optional[int] = None
        self.eos_id: Optional[int] = None
        self.pad_id: Optional[int] = None
        self.unk_id: Optional[int] = None

    def train(
        self,
        input_files: List[str],
        model_prefix: str,
        vocab_size: Optional[int] = None,
    ) -> None:
        """
        Train a new SentencePiece tokenizer.

        Args:
            input_files: List of text files for training
            model_prefix: Prefix for output model files
            vocab_size: Vocabulary size (uses config if not specified)
        """
        if vocab_size is None:
            vocab_size = self.config.vocab_size

        # Prepare training arguments
        train_args = {
            "input": ",".join(input_files),
            "model_prefix": model_prefix,
            "vocab_size": vocab_size,
            "model_type": self.config.model_type,
            "pad_id": 0,
            "unk_id": 1,
            "bos_id": 2,
            "eos_id": 3,
            "pad_piece": self.config.pad_token,
            "unk_piece": self.config.unk_token,
            "bos_piece": self.config.bos_token,
            "eos_piece": self.config.eos_token,
            # Additional special tokens for multimodal
            "user_defined_symbols": [
                self.config.img_token,
                self.config.audio_token,
                self.config.video_token,
                self.config.text_token,
            ],
            # Training parameters
            "character_coverage": 0.9995,
            "num_threads": os.cpu_count(),
            "train_extremely_large_corpus": True,
        }

        logger.info(f"Training SentencePiece tokenizer with vocab_size={vocab_size}")
        spm.SentencePieceTrainer.train(**train_args)
        logger.info(f"Tokenizer saved to {model_prefix}.model")

        # Load the trained model
        self.load(f"{model_prefix}.model")

    def load(self, model_path: str) -> None:
        """
        Load a trained SentencePiece model.

        Args:
            model_path: Path to the .model file
        """
        self.sp_model = spm.SentencePieceProcessor()
        self.sp_model.load(model_path)

        # Set special token IDs
        self.bos_id = self.sp_model.bos_id()
        self.eos_id = self.sp_model.eos_id()
        self.pad_id = self.sp_model.pad_id()
        self.unk_id = self.sp_model.unk_id()

        logger.info(f"Loaded tokenizer from {model_path}")
        logger.info(f"Vocabulary size: {self.vocab_size}")

    def encode(
        self,
        text: Union[str, List[str]],
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> Union[List[int], List[List[int]]]:
        """
        Encode text to token IDs.

        Args:
            text: Text string or list of strings
            add_bos: Whether to add BOS token
            add_eos: Whether to add EOS token

        Returns:
            Token IDs or list of token IDs
        """
        if self.sp_model is None:
            raise ValueError("Tokenizer not loaded. Call load() or train() first.")

        if isinstance(text, str):
            ids = self.sp_model.encode(text)
            if add_bos:
                ids = [self.bos_id] + ids
            if add_eos:
                ids = ids + [self.eos_id]
            return ids
        else:
            return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in text]

    def decode(
        self,
        ids: Union[List[int], List[List[int]]],
        skip_special_tokens: bool = True,
    ) -> Union[str, List[str]]:
        """
        Decode token IDs to text.

        Args:
            ids: Token IDs or list of token ID sequences
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text or list of texts
        """
        if self.sp_model is None:
            raise ValueError("Tokenizer not loaded. Call load() or train() first.")

        # Check if it's a batch of sequences
        if ids and isinstance(ids[0], list):
            return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in ids]

        # Single sequence
        if skip_special_tokens:
            # Remove special tokens
            ids = [
                id for id in ids
                if id not in [self.bos_id, self.eos_id, self.pad_id]
            ]

        return self.sp_model.decode(ids)

    def encode_as_pieces(self, text: str) -> List[str]:
        """
        Encode text to token pieces (subwords).

        Args:
            text: Input text

        Returns:
            List of token pieces
        """
        if self.sp_model is None:
            raise ValueError("Tokenizer not loaded. Call load() or train() first.")

        return self.sp_model.encode_as_pieces(text)

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        if self.sp_model is None:
            return self.config.vocab_size
        return self.sp_model.vocab_size()

    def __len__(self) -> int:
        """Get vocabulary size."""
        return self.vocab_size


def create_tokenizer(config: TokenizerConfig) -> GeminiTokenizer:
    """
    Create and initialize a tokenizer from configuration.

    Args:
        config: Tokenizer configuration

    Returns:
        Initialized GeminiTokenizer
    """
    tokenizer = GeminiTokenizer(config)

    if config.train_tokenizer and config.tokenizer_train_files:
        # Train a new tokenizer
        model_prefix = "tokenizer_model"
        tokenizer.train(
            input_files=config.tokenizer_train_files,
            model_prefix=model_prefix,
        )
        # Update config with model path
        config.model_path = f"{model_prefix}.model"
    elif config.model_path:
        # Load existing tokenizer
        tokenizer.load(config.model_path)
    else:
        logger.warning(
            "No tokenizer model path provided and train_tokenizer=False. "
            "Tokenizer will not be functional until loaded."
        )

    return tokenizer
