"""
Unit tests for TweetDataset class.

This module provides comprehensive tests for the TweetDataset class to ensure
correct behavior for tokenization, label handling, and HuggingFace compatibility
in the 5-class tweet sentiment classification system.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import torch

from tweet_classifier.config import DataConfig
from tweet_classifier.constants import LABEL_TO_ID, SENTIMENT_LABELS
from tweet_classifier.data.dataset import (
    TweetDataset,
    create_datasets_from_splits,
    load_dataset_from_csv,
)


class TestTweetDataset:
    """Test suite for TweetDataset class."""

    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer for testing."""
        tokenizer = MagicMock()
        tokenizer.pad_token = "[PAD]"
        tokenizer.eos_token = "[EOS]"

        # Mock tokenization output
        tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]]),
        }

        return tokenizer

    @pytest.fixture
    def sample_texts(self):
        """Sample tweet texts for testing."""
        return [
            "Great vaccine news today!",
            "This situation is terrible",
            "Just another day",
            "Amazing breakthrough in science",
            "Very concerning developments",
        ]

    @pytest.fixture
    def sample_labels_int(self):
        """Sample integer labels for 5-class classification."""
        return [
            4,
            0,
            2,
            3,
            1,
        ]  # Extremely Positive, Extremely Negative, Neutral, Positive, Negative

    @pytest.fixture
    def sample_labels_str(self):
        """Sample string labels for 5-class classification."""
        return [
            "Extremely Positive",
            "Extremely Negative",
            "Neutral",
            "Positive",
            "Negative",
        ]

    @pytest.fixture
    def sample_dataframe(self, sample_texts, sample_labels_str):
        """Sample DataFrame for testing."""
        return pd.DataFrame(
            {
                "OriginalTweet": sample_texts,
                "Sentiment": sample_labels_str,
                "UserName": ["user1", "user2", "user3", "user4", "user5"],
            }
        )

    @pytest.fixture
    def data_config(self):
        """DataConfig instance for testing."""
        return DataConfig(
            text_column="OriginalTweet",
            label_column="Sentiment",
            max_length=128,
            batch_size=16,
        )

    def test_init_with_list_inputs(
        self, sample_texts, sample_labels_int, mock_tokenizer
    ):
        """Test successful initialization with list inputs."""
        dataset = TweetDataset(
            texts=sample_texts,
            labels=sample_labels_int,
            tokenizer=mock_tokenizer,
            max_length=128,
        )

        assert len(dataset) == 5
        assert dataset.texts == sample_texts
        assert dataset.labels == sample_labels_int
        assert dataset.max_length == 128

        # Verify tokenizer was called
        mock_tokenizer.assert_called_once()

    def test_init_with_pandas_series(
        self, sample_texts, sample_labels_int, mock_tokenizer
    ):
        """Test successful initialization with pandas Series inputs."""
        texts_series = pd.Series(sample_texts)
        labels_series = pd.Series(sample_labels_int)

        dataset = TweetDataset(
            texts=texts_series, labels=labels_series, tokenizer=mock_tokenizer
        )

        assert len(dataset) == 5
        assert dataset.texts == sample_texts
        assert dataset.labels == sample_labels_int
        assert dataset.ids == [0, 1, 2, 3, 4]

    def test_init_without_labels(self, sample_texts, mock_tokenizer):
        """Test initialization without labels for inference."""
        dataset = TweetDataset(texts=sample_texts, tokenizer=mock_tokenizer)

        assert len(dataset) == 5
        assert dataset.labels is None
        assert dataset.texts == sample_texts

    def test_init_with_string_labels(
        self, sample_texts, sample_labels_str, mock_tokenizer
    ):
        """Test initialization with string labels converts to integers."""
        dataset = TweetDataset(
            texts=sample_texts, labels=sample_labels_str, tokenizer=mock_tokenizer
        )

        expected_int_labels = [LABEL_TO_ID[label] for label in sample_labels_str]
        assert dataset.labels == expected_int_labels

    def test_init_empty_texts_raises_error(self, mock_tokenizer):
        """Test that empty texts list raises ValueError."""
        with pytest.raises(ValueError, match="texts cannot be empty"):
            TweetDataset(texts=[], tokenizer=mock_tokenizer)

    def test_init_wrong_type_raises_error(self, mock_tokenizer):
        """Test that wrong input types raise TypeError."""
        with pytest.raises(TypeError, match="texts must be a list or pd.Series"):
            TweetDataset(texts="invalid", tokenizer=mock_tokenizer)

        with pytest.raises(TypeError, match="labels must be a list or pd.Series"):
            TweetDataset(texts=["text"], labels="invalid", tokenizer=mock_tokenizer)

    def test_init_mismatched_lengths_raises_error(self, mock_tokenizer):
        """Test that mismatched text/label lengths raise ValueError."""
        texts = ["text1", "text2"]
        labels = [1]

        with pytest.raises(ValueError, match="Length mismatch"):
            TweetDataset(texts=texts, labels=labels, tokenizer=mock_tokenizer)

    def test_init_invalid_labels_raises_error(self, mock_tokenizer):
        """Test that invalid label values raise ValueError."""
        texts = ["text1", "text2"]
        labels = [1, 5]  # 5 is invalid for 5-class classification

        with pytest.raises(ValueError, match="Invalid label values"):
            TweetDataset(texts=texts, labels=labels, tokenizer=mock_tokenizer)

    def test_init_unknown_string_label_raises_error(self, mock_tokenizer):
        """Test that unknown string labels raise ValueError."""
        texts = ["text1"]
        labels = ["Unknown Sentiment"]

        with pytest.raises(ValueError, match="Unknown sentiment label"):
            TweetDataset(texts=texts, labels=labels, tokenizer=mock_tokenizer)

    def test_init_handles_none_empty_texts(self, mock_tokenizer):
        """Test that None and empty string texts are handled."""
        texts = ["valid text", None, "", "another text"]
        labels = [1, 2, 3, 4]

        dataset = TweetDataset(texts=texts, labels=labels, tokenizer=mock_tokenizer)

        # None and empty strings should be converted to single space
        expected_texts = ["valid text", " ", " ", "another text"]
        assert dataset.texts == expected_texts

    def test_tokenizer_pad_token_handling(self, sample_texts, mock_tokenizer):
        """Test that missing pad_token is set correctly."""
        mock_tokenizer.pad_token = None

        TweetDataset(texts=sample_texts, tokenizer=mock_tokenizer)

        # Should set pad_token to eos_token
        assert mock_tokenizer.pad_token == mock_tokenizer.eos_token

    def test_len_method(self, sample_texts, mock_tokenizer):
        """Test __len__ method returns correct count."""
        dataset = TweetDataset(texts=sample_texts, tokenizer=mock_tokenizer)
        assert len(dataset) == 5

    def test_getitem_with_labels(self, sample_texts, sample_labels_int, mock_tokenizer):
        """Test __getitem__ returns correct format with labels."""
        # Setup mock tokenizer to return proper tensor format
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor(
                [
                    [1, 2, 3, 0, 0],
                    [4, 5, 6, 7, 0],
                    [8, 9, 10, 11, 12],
                    [13, 14, 15, 0, 0],
                    [16, 17, 18, 19, 0],
                ]
            ),
            "attention_mask": torch.tensor(
                [
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                ]
            ),
        }

        dataset = TweetDataset(
            texts=sample_texts, labels=sample_labels_int, tokenizer=mock_tokenizer
        )

        item = dataset[0]

        assert isinstance(item, dict)
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item

        assert isinstance(item["input_ids"], torch.Tensor)
        assert isinstance(item["attention_mask"], torch.Tensor)
        assert isinstance(item["labels"], torch.Tensor)

        # Check label value
        assert item["labels"].item() == sample_labels_int[0]

    def test_getitem_without_labels(self, sample_texts, mock_tokenizer):
        """Test __getitem__ returns correct format without labels."""
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor(
                [
                    [1, 2, 3, 0, 0],
                    [4, 5, 6, 7, 0],
                    [8, 9, 10, 11, 12],
                    [13, 14, 15, 0, 0],
                    [16, 17, 18, 19, 0],
                ]
            ),
            "attention_mask": torch.tensor(
                [
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                ]
            ),
        }

        dataset = TweetDataset(texts=sample_texts, tokenizer=mock_tokenizer)

        item = dataset[0]

        assert isinstance(item, dict)
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" not in item

    def test_getitem_index_bounds(self, sample_texts, mock_tokenizer):
        """Test __getitem__ raises IndexError for out-of-bounds indices."""
        dataset = TweetDataset(texts=sample_texts, tokenizer=mock_tokenizer)

        with pytest.raises(IndexError, match="Index .* out of range"):
            dataset[10]

        with pytest.raises(IndexError, match="Index .* out of range"):
            dataset[-1]

    def test_from_dataframe_with_labels(
        self, sample_dataframe, data_config, mock_tokenizer
    ):
        """Test from_dataframe class method with labels."""
        dataset = TweetDataset.from_dataframe(
            df=sample_dataframe,
            tokenizer=mock_tokenizer,
            config=data_config,
            include_labels=True,
        )

        assert len(dataset) == 5
        assert dataset.texts == sample_dataframe["OriginalTweet"].tolist()

        # Check that string labels were converted to integers
        expected_labels = [
            LABEL_TO_ID[label] for label in sample_dataframe["Sentiment"]
        ]
        assert dataset.labels == expected_labels

    def test_from_dataframe_without_labels(
        self, sample_dataframe, data_config, mock_tokenizer
    ):
        """Test from_dataframe class method without labels."""
        dataset = TweetDataset.from_dataframe(
            df=sample_dataframe,
            tokenizer=mock_tokenizer,
            config=data_config,
            include_labels=False,
        )

        assert len(dataset) == 5
        assert dataset.labels is None

    def test_from_dataframe_missing_text_column(
        self, sample_dataframe, data_config, mock_tokenizer
    ):
        """Test from_dataframe raises error for missing text column."""
        df_missing_text = sample_dataframe.drop(columns=["OriginalTweet"])

        with pytest.raises(KeyError, match="Text column .* not found"):
            TweetDataset.from_dataframe(
                df=df_missing_text, tokenizer=mock_tokenizer, config=data_config
            )

    def test_from_dataframe_missing_label_column_warning(
        self, sample_dataframe, data_config, mock_tokenizer
    ):
        """Test from_dataframe handles missing label column with warning."""
        df_missing_labels = sample_dataframe.drop(columns=["Sentiment"])

        # The function logs a warning, we test that it handles missing labels gracefully
        dataset = TweetDataset.from_dataframe(
            df=df_missing_labels,
            tokenizer=mock_tokenizer,
            config=data_config,
            include_labels=True,
        )

        assert len(dataset) == 5
        assert dataset.labels is None

    @patch("tweet_classifier.data.dataset.pd.read_csv")
    @patch("tweet_classifier.data.dataset.Path.exists")
    def test_load_dataset_from_csv(
        self, mock_exists, mock_read_csv, sample_dataframe, data_config, mock_tokenizer
    ):
        """Test load_dataset_from_csv function."""
        mock_exists.return_value = True
        mock_read_csv.return_value = sample_dataframe

        dataset = load_dataset_from_csv(
            csv_path="test.csv", tokenizer=mock_tokenizer, config=data_config
        )

        assert len(dataset) == 5
        mock_read_csv.assert_called_once_with(Path("test.csv"))

    @patch("tweet_classifier.data.dataset.Path.exists")
    def test_load_dataset_from_csv_file_not_found(
        self, mock_exists, data_config, mock_tokenizer
    ):
        """Test load_dataset_from_csv raises error for missing file."""
        mock_exists.return_value = False

        with pytest.raises(FileNotFoundError, match="CSV file not found"):
            load_dataset_from_csv(
                csv_path="nonexistent.csv", tokenizer=mock_tokenizer, config=data_config
            )

    @patch("tweet_classifier.data.dataset.load_dataset_from_csv")
    @patch("pathlib.Path.exists")
    def test_create_datasets_from_splits(
        self, mock_exists, mock_load_dataset, data_config, mock_tokenizer
    ):
        """Test create_datasets_from_splits function."""
        # Mock directory and files exist
        mock_exists.return_value = True

        # Mock dataset loading
        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_load_dataset.return_value = mock_dataset

        datasets = create_datasets_from_splits(
            splits_dir="data/splits", tokenizer=mock_tokenizer, config=data_config
        )

        assert "train" in datasets
        assert "val" in datasets
        assert "test" in datasets

        # Should be called 3 times (train, val, test)
        assert mock_load_dataset.call_count == 3

    @patch("pathlib.Path.exists")
    def test_create_datasets_from_splits_missing_directory(
        self, mock_exists, data_config, mock_tokenizer
    ):
        """Test create_datasets_from_splits raises error for missing directory."""
        mock_exists.return_value = False

        with pytest.raises(FileNotFoundError, match="Splits directory not found"):
            create_datasets_from_splits(
                splits_dir="nonexistent", tokenizer=mock_tokenizer, config=data_config
            )

    @patch("tweet_classifier.data.dataset.load_dataset_from_csv")
    @patch("pathlib.Path.exists")
    def test_create_datasets_from_splits_missing_train_file(
        self, mock_exists, mock_load_dataset, data_config, mock_tokenizer
    ):
        """Test create_datasets_from_splits raises error for missing train file."""
        # Directory exists, then train.csv doesn't exist
        mock_exists.side_effect = [True, False]  # splits_dir exists, train.csv doesn't

        with pytest.raises(FileNotFoundError, match="Training split not found"):
            create_datasets_from_splits(
                splits_dir="data/splits", tokenizer=mock_tokenizer, config=data_config
            )

    def test_convert_labels_to_int_mixed_types(self, sample_texts, mock_tokenizer):
        """Test _convert_labels_to_int handles mixed string and integer labels."""
        mixed_labels = ["Positive", 2, "Negative", 4]

        dataset = TweetDataset(
            texts=sample_texts[:4], labels=mixed_labels, tokenizer=mock_tokenizer
        )

        expected_labels = [
            3,
            2,
            1,
            4,
        ]  # Positive=3, Neutral=2, Negative=1, Extremely Positive=4
        assert dataset.labels == expected_labels

    def test_convert_labels_to_int_invalid_type(self, sample_texts, mock_tokenizer):
        """Test _convert_labels_to_int raises error for invalid label types."""
        invalid_labels = [1.5]  # Float not supported

        with pytest.raises(TypeError, match="Label must be string or int"):
            TweetDataset(
                texts=sample_texts[:1], labels=invalid_labels, tokenizer=mock_tokenizer
            )

    def test_tensor_cloning_prevents_memory_leaks(
        self, sample_texts, sample_labels_int, mock_tokenizer
    ):
        """Test that tensors are properly cloned to prevent memory leaks."""
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor(
                [
                    [1, 2, 3, 0, 0],
                    [4, 5, 6, 7, 0],
                    [8, 9, 10, 11, 12],
                    [13, 14, 15, 0, 0],
                    [16, 17, 18, 19, 0],
                ]
            ),
            "attention_mask": torch.tensor(
                [
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                ]
            ),
        }

        dataset = TweetDataset(
            texts=sample_texts, labels=sample_labels_int, tokenizer=mock_tokenizer
        )

        item1 = dataset[0]
        item2 = dataset[0]

        # Tensors should be cloned, not the same object
        assert item1["input_ids"] is not item2["input_ids"]
        assert torch.equal(item1["input_ids"], item2["input_ids"])

    def test_dataloader_compatibility(
        self, sample_texts, sample_labels_int, mock_tokenizer
    ):
        """Test that dataset works with PyTorch DataLoader."""
        from torch.utils.data import DataLoader

        mock_tokenizer.return_value = {
            "input_ids": torch.tensor(
                [
                    [1, 2, 3, 0, 0],
                    [4, 5, 6, 7, 0],
                    [8, 9, 10, 11, 12],
                    [13, 14, 15, 0, 0],
                    [16, 17, 18, 19, 0],
                ]
            ),
            "attention_mask": torch.tensor(
                [
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 0],
                ]
            ),
        }

        dataset = TweetDataset(
            texts=sample_texts, labels=sample_labels_int, tokenizer=mock_tokenizer
        )

        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

        batch = next(iter(dataloader))

        assert isinstance(batch, dict)
        assert "input_ids" in batch
        assert "attention_mask" in batch
        assert "labels" in batch

        # Check batch dimensions
        assert batch["input_ids"].shape[0] == 2  # batch size
        assert batch["labels"].shape[0] == 2

    def test_all_sentiment_classes_supported(self, mock_tokenizer):
        """Test that all 5 sentiment classes are properly supported."""
        texts = ["text1", "text2", "text3", "text4", "text5"]
        labels = [0, 1, 2, 3, 4]  # All 5 classes

        dataset = TweetDataset(texts=texts, labels=labels, tokenizer=mock_tokenizer)

        assert dataset.labels == labels

        # Test with string labels too
        string_labels = list(SENTIMENT_LABELS.values())
        dataset2 = TweetDataset(
            texts=texts, labels=string_labels, tokenizer=mock_tokenizer
        )

        expected_int_labels = [LABEL_TO_ID[label] for label in string_labels]
        assert dataset2.labels == expected_int_labels

    def test_tokenization_parameters_respected(self, sample_texts, mock_tokenizer):
        """Test that tokenization parameters are properly passed."""
        TweetDataset(
            texts=sample_texts,
            tokenizer=mock_tokenizer,
            max_length=256,
            padding="longest",
            truncation=False,
        )

        # Check that tokenizer was called with correct parameters
        mock_tokenizer.assert_called_once_with(
            sample_texts,
            add_special_tokens=True,
            max_length=256,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        )

    def test_performance_with_large_dataset(self, mock_tokenizer):
        """Test dataset performance with larger number of samples."""
        import time

        # Create larger dataset
        large_texts = [f"Sample tweet text {i}" for i in range(1000)]
        large_labels = [i % 5 for i in range(1000)]  # Cycle through 5 classes

        # Mock tokenizer to return appropriate tensors
        mock_tokenizer.return_value = {
            "input_ids": torch.randint(0, 1000, (1000, 128)),
            "attention_mask": torch.ones(1000, 128),
        }

        start_time = time.time()
        dataset = TweetDataset(
            texts=large_texts, labels=large_labels, tokenizer=mock_tokenizer
        )
        init_time = time.time() - start_time

        # Initialization should be reasonably fast (< 5 seconds)
        assert init_time < 5.0

        # Test random access performance
        start_time = time.time()
        for i in range(100):
            _ = dataset[i * 10]  # Access every 10th item
        access_time = time.time() - start_time

        # Access should be fast (< 1 second for 100 accesses)
        assert access_time < 1.0
