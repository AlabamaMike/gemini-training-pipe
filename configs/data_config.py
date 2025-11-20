"""Data pipeline configuration for Gemini."""

from dataclasses import dataclass, field
from typing import Optional, List, Dict


@dataclass
class TokenizerConfig:
    """Configuration for the tokenizer."""

    # Tokenizer type
    tokenizer_type: str = "sentencepiece"  # Options: "sentencepiece", "tiktoken"

    # Vocabulary
    vocab_size: int = 256000
    model_path: Optional[str] = None  # Path to trained tokenizer model

    # Training (if training a new tokenizer)
    train_tokenizer: bool = False
    tokenizer_train_files: List[str] = field(default_factory=list)
    model_type: str = "unigram"  # Options: "unigram", "bpe", "word", "char"

    # Special tokens
    bos_token: str = "<s>"
    eos_token: str = "</s>"
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"

    # Additional special tokens for multimodal (Phase 2+)
    img_token: str = "[IMG]"
    audio_token: str = "[AUDIO]"
    video_token: str = "[VIDEO]"
    text_token: str = "[TEXT]"


@dataclass
class DataConfig:
    """
    Configuration for the data pipeline.

    This defines how data is loaded, preprocessed, and batched.
    """

    # Tokenizer configuration
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)

    # Data sources (Phase 1: text only)
    train_data_paths: List[str] = field(default_factory=list)
    val_data_paths: List[str] = field(default_factory=list)
    test_data_paths: List[str] = field(default_factory=list)

    # Data format
    data_format: str = "jsonl"  # Options: "jsonl", "tfrecord", "parquet", "text"

    # Preprocessing
    max_seq_len: int = 2048
    min_seq_len: int = 64  # Minimum sequence length to include

    # Data loading
    shuffle_buffer_size: int = 10000
    prefetch_size: int = 2
    num_workers: int = 4

    # Data mixing (for multiple datasets)
    dataset_weights: Dict[str, float] = field(default_factory=dict)
    sampling_strategy: str = "proportional"  # Options: "proportional", "temperature", "uniform"
    temperature: float = 1.0  # For temperature sampling

    # Quality filtering
    enable_quality_filter: bool = True
    min_quality_score: float = 0.5

    # Deduplication
    enable_deduplication: bool = True
    dedup_field: str = "text"  # Field to use for deduplication

    # Safety filtering
    enable_safety_filter: bool = True

    # Packing (packing multiple sequences into one)
    enable_packing: bool = True
    packing_bin_size: int = 2048

    # Caching
    cache_dir: Optional[str] = None
    use_cache: bool = True

    def __post_init__(self):
        """Validate configuration after initialization."""
        assert self.max_seq_len > 0, "max_seq_len must be positive"
        assert self.min_seq_len > 0, "min_seq_len must be positive"
        assert self.min_seq_len <= self.max_seq_len, "min_seq_len must be <= max_seq_len"


def get_data_config(
    model_size: str = "medium",
    debug: bool = False,
) -> DataConfig:
    """
    Get a data configuration for the specified model size.

    Args:
        model_size: One of "small", "medium", "large", "ultra"
        debug: If True, use smaller values for quick testing

    Returns:
        DataConfig for the specified size
    """
    if debug:
        return DataConfig(
            max_seq_len=512,
            shuffle_buffer_size=100,
            prefetch_size=1,
        )

    # Base configurations for different model sizes
    configs = {
        "small": DataConfig(
            max_seq_len=1024,
            shuffle_buffer_size=5000,
        ),
        "medium": DataConfig(
            max_seq_len=2048,
            shuffle_buffer_size=10000,
        ),
        "large": DataConfig(
            max_seq_len=4096,
            shuffle_buffer_size=20000,
        ),
        "ultra": DataConfig(
            max_seq_len=8192,
            shuffle_buffer_size=50000,
        ),
    }

    if model_size not in configs:
        raise ValueError(
            f"Unknown model size: {model_size}. "
            f"Available sizes: {', '.join(configs.keys())}"
        )

    return configs[model_size]
