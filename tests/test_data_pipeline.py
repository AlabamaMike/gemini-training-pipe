"""Tests for data pipeline components."""

import pytest
import tempfile
import json
from pathlib import Path

from data.preprocessing.text_preprocessing import TextPreprocessor
from data.tokenizer.tokenizer_utils import GeminiTokenizer
from configs.data_config import TokenizerConfig


class TestTextPreprocessor:
    """Test text preprocessing."""

    def test_clean_text(self):
        """Test text cleaning."""
        preprocessor = TextPreprocessor()

        # Test HTML removal
        text = "<p>Hello <b>world</b>!</p>"
        cleaned = preprocessor.clean_text(text)
        assert "<" not in cleaned
        assert ">" not in cleaned

        # Test multiple spaces
        text = "Hello    world"
        cleaned = preprocessor.clean_text(text)
        assert "    " not in cleaned

    def test_quality_score(self):
        """Test quality scoring."""
        preprocessor = TextPreprocessor()

        # Good quality text
        good_text = "This is a well-written sentence with proper structure."
        score = preprocessor.calculate_quality_score(good_text)
        assert score > 0.5

        # Low quality text (too many caps)
        bad_text = "THIS IS ALL CAPS AND PROBABLY LOW QUALITY"
        score = preprocessor.calculate_quality_score(bad_text)
        assert score < 0.9

    def test_is_valid(self):
        """Test validation."""
        preprocessor = TextPreprocessor(min_length=10)

        # Valid text
        valid_text = "This is a valid sentence."
        assert preprocessor.is_valid(valid_text) == True

        # Too short
        short_text = "Hi"
        assert preprocessor.is_valid(short_text) == False


class TestTokenizer:
    """Test tokenizer."""

    def test_tokenizer_creation(self):
        """Test tokenizer can be created."""
        config = TokenizerConfig(vocab_size=1000)
        tokenizer = GeminiTokenizer(config)

        assert tokenizer is not None
        assert tokenizer.config.vocab_size == 1000


class TestDataLoading:
    """Test data loading."""

    def test_jsonl_reading(self):
        """Test reading JSONL data."""
        from data.pipeline.data_loader import TextDataset
        from configs.data_config import TokenizerConfig

        # Create temporary JSONL file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            data = [
                {"text": "This is the first sentence."},
                {"text": "This is the second sentence."},
                {"text": "This is the third sentence."},
            ]
            for item in data:
                f.write(json.dumps(item) + "\n")
            temp_file = f.name

        # Create mock tokenizer (won't actually tokenize for this test)
        config = TokenizerConfig(vocab_size=1000)
        tokenizer = GeminiTokenizer(config)

        # Note: This test would need a trained tokenizer to work fully
        # For now, just test that the file can be read
        try:
            dataset = TextDataset(
                data_paths=[temp_file],
                tokenizer=tokenizer,
                max_seq_len=128,
            )
            # The dataset object should be created successfully
            assert dataset is not None
        finally:
            # Clean up
            Path(temp_file).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
