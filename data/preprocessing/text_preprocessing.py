"""Text preprocessing utilities for Gemini."""

import re
import unicodedata
from typing import List, Optional, Dict, Any
import logging


logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Text preprocessing pipeline for Gemini training data.

    Implements cleaning, normalization, and quality filtering as described
    in the implementation plan.
    """

    def __init__(
        self,
        min_length: int = 10,
        max_length: Optional[int] = None,
        enable_quality_filter: bool = True,
        min_quality_score: float = 0.5,
    ):
        """
        Initialize the text preprocessor.

        Args:
            min_length: Minimum text length (in characters)
            max_length: Maximum text length (in characters)
            enable_quality_filter: Whether to apply quality filtering
            min_quality_score: Minimum quality score threshold
        """
        self.min_length = min_length
        self.max_length = max_length
        self.enable_quality_filter = enable_quality_filter
        self.min_quality_score = min_quality_score

    def clean_text(self, text: str) -> str:
        """
        Clean text by removing artifacts and normalizing.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        # Unicode normalization (NFKC form)
        text = unicodedata.normalize("NFKC", text)

        # Remove HTML tags (basic)
        text = re.sub(r"<[^>]+>", "", text)

        # Remove multiple spaces
        text = re.sub(r"\s+", " ", text)

        # Remove multiple newlines (keep max 2)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    def normalize_spelling(self, text: str) -> str:
        """
        Normalize common spelling oddities.

        Args:
            text: Input text

        Returns:
            Normalized text
        """
        # Normalize quotes
        text = re.sub(r"[''`]", "'", text)
        text = re.sub(r"[""«»]", '"', text)

        # Normalize dashes
        text = re.sub(r"[‐‑‒–—―]", "-", text)

        # Normalize ellipsis
        text = re.sub(r"\.{3,}", "...", text)

        return text

    def calculate_quality_score(self, text: str) -> float:
        """
        Calculate a quality score for the text.

        This is a simple heuristic-based scorer. In production, you might
        use a trained classifier.

        Args:
            text: Input text

        Returns:
            Quality score between 0 and 1
        """
        score = 1.0

        # Length check
        if len(text) < self.min_length:
            return 0.0

        # Word count
        words = text.split()
        num_words = len(words)

        if num_words < 5:
            score *= 0.5

        # Average word length (too short or too long is suspicious)
        if num_words > 0:
            avg_word_length = sum(len(w) for w in words) / num_words
            if avg_word_length < 2 or avg_word_length > 15:
                score *= 0.7

        # Ratio of alphabetic characters
        alpha_chars = sum(c.isalpha() for c in text)
        total_chars = len(text)
        if total_chars > 0:
            alpha_ratio = alpha_chars / total_chars
            if alpha_ratio < 0.5:  # Too few letters
                score *= 0.6

        # Ratio of uppercase characters (all caps is suspicious)
        upper_chars = sum(c.isupper() for c in text)
        if alpha_chars > 0:
            upper_ratio = upper_chars / alpha_chars
            if upper_ratio > 0.5:  # Too many caps
                score *= 0.7

        # Ratio of digits (too many digits is suspicious)
        digit_chars = sum(c.isdigit() for c in text)
        if total_chars > 0:
            digit_ratio = digit_chars / total_chars
            if digit_ratio > 0.3:
                score *= 0.8

        # Check for repetitive patterns (like "aaaaaa")
        if re.search(r"(.)\1{5,}", text):
            score *= 0.5

        return max(0.0, min(1.0, score))

    def is_valid(self, text: str) -> bool:
        """
        Check if text passes quality filters.

        Args:
            text: Input text

        Returns:
            True if text is valid
        """
        # Length check
        if len(text) < self.min_length:
            return False

        if self.max_length and len(text) > self.max_length:
            return False

        # Quality check
        if self.enable_quality_filter:
            score = self.calculate_quality_score(text)
            if score < self.min_quality_score:
                return False

        return True

    def preprocess(self, text: str) -> Optional[str]:
        """
        Full preprocessing pipeline.

        Args:
            text: Input text

        Returns:
            Preprocessed text or None if invalid
        """
        # Clean text
        text = self.clean_text(text)

        # Normalize spelling
        text = self.normalize_spelling(text)

        # Validate
        if not self.is_valid(text):
            return None

        return text

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts.

        Args:
            texts: List of input texts

        Returns:
            List of valid preprocessed texts
        """
        results = []
        for text in texts:
            processed = self.preprocess(text)
            if processed is not None:
                results.append(processed)

        return results


def detect_language(text: str) -> str:
    """
    Simple language detection (placeholder).

    In production, use a library like langdetect or fasttext.

    Args:
        text: Input text

    Returns:
        Language code (e.g., 'en', 'es', 'fr')
    """
    # Placeholder: always return English
    # TODO: Implement proper language detection
    return "en"


def remove_duplicates(texts: List[str], threshold: float = 0.9) -> List[str]:
    """
    Remove near-duplicate texts.

    Args:
        texts: List of texts
        threshold: Similarity threshold for deduplication

    Returns:
        Deduplicated list of texts
    """
    # Simple exact deduplication
    seen = set()
    unique_texts = []

    for text in texts:
        # Use a hash for efficient lookup
        text_hash = hash(text)
        if text_hash not in seen:
            seen.add(text_hash)
            unique_texts.append(text)

    logger.info(f"Removed {len(texts) - len(unique_texts)} duplicate texts")
    return unique_texts


def filter_safety(text: str, blocked_terms: Optional[List[str]] = None) -> bool:
    """
    Basic safety filtering.

    In production, use a comprehensive content moderation system.

    Args:
        text: Input text
        blocked_terms: List of blocked terms

    Returns:
        True if text is safe
    """
    if blocked_terms is None:
        blocked_terms = []

    # Convert to lowercase for checking
    text_lower = text.lower()

    # Check for blocked terms
    for term in blocked_terms:
        if term.lower() in text_lower:
            return False

    return True
