"""Script to train a SentencePiece tokenizer for Gemini."""

import argparse
import logging
from pathlib import Path
from typing import List

from configs.data_config import TokenizerConfig
from data.tokenizer.tokenizer_utils import GeminiTokenizer


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def collect_text_files(data_dir: str, pattern: str = "*.txt") -> List[str]:
    """
    Collect all text files from a directory.

    Args:
        data_dir: Directory containing text files
        pattern: File pattern to match

    Returns:
        List of file paths
    """
    data_path = Path(data_dir)
    files = list(data_path.glob(pattern))
    logger.info(f"Found {len(files)} files matching pattern {pattern}")
    return [str(f) for f in files]


def main():
    parser = argparse.ArgumentParser(
        description="Train a SentencePiece tokenizer for Gemini"
    )
    parser.add_argument(
        "--input-files",
        type=str,
        nargs="+",
        required=True,
        help="Input text files for training",
    )
    parser.add_argument(
        "--model-prefix",
        type=str,
        default="gemini_tokenizer",
        help="Output model prefix",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=256000,
        help="Vocabulary size (default: 256000)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="unigram",
        choices=["unigram", "bpe", "word", "char"],
        help="Tokenizer model type (default: unigram)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        help="Directory containing training data (alternative to --input-files)",
    )
    parser.add_argument(
        "--file-pattern",
        type=str,
        default="*.txt",
        help="File pattern for --data-dir option",
    )

    args = parser.parse_args()

    # Collect input files
    if args.data_dir:
        input_files = collect_text_files(args.data_dir, args.file_pattern)
    else:
        input_files = args.input_files

    if not input_files:
        raise ValueError("No input files provided")

    logger.info(f"Training tokenizer with {len(input_files)} input files")
    logger.info(f"Vocabulary size: {args.vocab_size}")
    logger.info(f"Model type: {args.model_type}")

    # Create tokenizer config
    config = TokenizerConfig(
        vocab_size=args.vocab_size,
        model_type=args.model_type,
    )

    # Create and train tokenizer
    tokenizer = GeminiTokenizer(config)
    tokenizer.train(
        input_files=input_files,
        model_prefix=args.model_prefix,
        vocab_size=args.vocab_size,
    )

    # Test the tokenizer
    test_text = "Hello, this is a test sentence for the Gemini tokenizer."
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)

    logger.info(f"\nTest encoding:")
    logger.info(f"Original: {test_text}")
    logger.info(f"Tokens: {tokens}")
    logger.info(f"Token pieces: {tokenizer.encode_as_pieces(test_text)}")
    logger.info(f"Decoded: {decoded}")
    logger.info(f"\nTokenizer saved to {args.model_prefix}.model")


if __name__ == "__main__":
    main()
