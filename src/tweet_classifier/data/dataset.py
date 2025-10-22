"""
PyTorch Dataset class for coronavirus tweet sentiment classification.

This module provides a custom Dataset class for loading and processing tweet data
for 5-class sentiment classification. It handles tokenization, padding, and proper
formatting for use with HuggingFace Trainer and PyTorch DataLoader.

The dataset supports both training (with labels) and inference (without labels)
scenarios and integrates seamlessly with the project's configuration system.

Example:
    Basic usage with tokenizer:
        >>> from transformers import AutoTokenizer
        >>> from tweet_classifier.data.dataset import TweetDataset
        >>> import pandas as pd
        >>>
        >>> tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        >>> texts = ["Great vaccine news!", "Terrible situation"]
        >>> labels = [3, 1]  # Positive, Negative
        >>>
        >>> dataset = TweetDataset(texts, tokenizer, labels=labels)
        >>> item = dataset[0]
        >>> print(item.keys())  # dict_keys(['input_ids', 'attention_mask', 'labels'])

    Loading from DataFrame:
        >>> df = pd.read_csv("data/splits/train.csv")
        >>> dataset = TweetDataset.from_dataframe(df, tokenizer, config)
        >>> print(f"Dataset size: {len(dataset)}")
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from tweet_classifier.config import DataConfig
from tweet_classifier.constants import LABEL_TO_ID

logger = logging.getLogger(__name__)


class TweetDataset(Dataset):
    """
    PyTorch Dataset for tweet sentiment classification.

    This dataset handles tokenization and formatting of tweet texts for
    5-class sentiment classification using HuggingFace transformers.

    Attributes:
        texts: List of tweet texts
        labels: Optional list of sentiment labels (0-4)
        tokenizer: HuggingFace tokenizer for text encoding
        max_length: Maximum sequence length for tokenization
        encodings: Tokenized and encoded texts
    """

    def __init__(
        self,
        texts: list[str] | pd.Series,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        labels: list[int] | pd.Series | None = None,
        max_length: int = 128,
        padding: str = "max_length",
        truncation: bool = True,
    ):
        """
        Initialize the TweetDataset.

        Args:
            texts: List or Series of tweet texts
            tokenizer: HuggingFace tokenizer for encoding texts
            labels: Optional list or Series of labels (0-4 for 5 classes)
            max_length: Maximum sequence length for tokenization
            padding: Padding strategy ('max_length', 'longest', or False)
            truncation: Whether to truncate sequences longer than max_length

        Raises:
            ValueError: If texts is empty or labels length doesn't match texts
            TypeError: If inputs are not of expected types
        """
        # Validate and convert texts
        if isinstance(texts, pd.Series):
            self.texts = texts.values.tolist()
            self.ids = texts.index.tolist()
        elif isinstance(texts, list):
            self.texts = texts
            self.ids = list(range(len(texts)))
        else:
            raise TypeError("texts must be a list or pd.Series")

        if len(self.texts) == 0:
            raise ValueError("texts cannot be empty")

        # Handle None or empty strings in texts
        self.texts = [
            text if text is not None and text != "" else " " for text in self.texts
        ]

        # Validate and convert labels
        if labels is not None:
            if isinstance(labels, pd.Series):
                self.labels = labels.values.tolist()
            elif isinstance(labels, list):
                self.labels = labels
            else:
                raise TypeError("labels must be a list or pd.Series")

            if len(self.labels) != len(self.texts):
                raise ValueError(
                    f"Length mismatch: {len(self.texts)} texts vs "
                    f"{len(self.labels)} labels"
                )

            # Convert string labels to integers if needed
            self.labels = self._convert_labels_to_int(self.labels)

            # Validate label values
            invalid_labels = [lbl for lbl in self.labels if lbl not in range(5)]
            if invalid_labels:
                raise ValueError(
                    f"Invalid label values {invalid_labels}. "
                    f"Labels must be 0-4 for 5-class classification"
                )
        else:
            self.labels = None

        # Store tokenizer and parameters
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation

        # Check and set pad_token if not set
        if self.tokenizer.pad_token is None:
            logger.warning("Tokenizer has no pad_token. Setting pad_token = eos_token")
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Tokenize all texts
        logger.info(f"Tokenizing {len(self.texts)} texts with max_length={max_length}")
        self.encodings = self.tokenizer(
            self.texts,
            add_special_tokens=True,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            return_tensors="pt",
        )

        logger.info(f"Dataset initialized with {len(self)} samples")

    def _convert_labels_to_int(self, labels: list[str | int]) -> list[int]:
        """
        Convert string labels to integer labels if needed.

        Args:
            labels: List of labels (strings or integers)

        Returns:
            List of integer labels (0-4)
        """
        converted = []
        for label in labels:
            if isinstance(label, str):
                if label in LABEL_TO_ID:
                    converted.append(LABEL_TO_ID[label])
                else:
                    raise ValueError(f"Unknown sentiment label: {label}")
            elif isinstance(label, (int, np.integer)):
                int_label = int(label)
                if int_label not in range(5):
                    raise ValueError(
                        f"Invalid label value: {int_label}. Labels must be 0-4 for 5-class classification"
                    )
                converted.append(int_label)
            else:
                raise TypeError(f"Label must be string or int, got {type(label)}")
        return converted

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Get a single item from the dataset.

        Args:
            idx: Index of the item to retrieve

        Returns:
            Dictionary containing tokenized inputs and optional labels

        Raises:
            IndexError: If idx is out of bounds
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(
                f"Index {idx} out of range for dataset of size {len(self)}"
            )

        # Build item dictionary with tokenized inputs
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}

        # Add labels if available
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        config: DataConfig,
        include_labels: bool = True,
    ) -> "TweetDataset":
        """
        Create a TweetDataset from a DataFrame using DataConfig settings.

        Args:
            df: DataFrame containing tweets and labels
            tokenizer: HuggingFace tokenizer
            config: DataConfig instance with column names and settings
            include_labels: Whether to include labels from DataFrame

        Returns:
            TweetDataset instance

        Raises:
            KeyError: If required columns are missing from DataFrame
        """
        # Validate required columns
        if config.text_column not in df.columns:
            raise KeyError(f"Text column '{config.text_column}' not found in DataFrame")

        texts = df[config.text_column]

        # Get labels if requested and available
        labels = None
        if include_labels:
            if config.label_column not in df.columns:
                logger.warning(
                    f"Label column '{config.label_column}' not found, "
                    f"proceeding without labels"
                )
            else:
                labels = df[config.label_column]

        return cls(
            texts=texts,
            tokenizer=tokenizer,
            labels=labels,
            max_length=config.max_length,
        )


def load_dataset_from_csv(
    csv_path: str | Path,
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
    config: DataConfig,
    include_labels: bool = True,
) -> TweetDataset:
    """
    Load a TweetDataset from a CSV file.

    Args:
        csv_path: Path to the CSV file
        tokenizer: HuggingFace tokenizer
        config: DataConfig instance
        include_labels: Whether to include labels

    Returns:
        TweetDataset instance

    Raises:
        FileNotFoundError: If CSV file doesn't exist
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    logger.info(f"Loading dataset from {csv_path}")
    df = pd.read_csv(csv_path)

    return TweetDataset.from_dataframe(
        df=df,
        tokenizer=tokenizer,
        config=config,
        include_labels=include_labels,
    )


def create_datasets_from_splits(
    splits_dir: str | Path,
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
    config: DataConfig,
    load_test: bool = True,
) -> dict[str, TweetDataset]:
    """
    Create train, validation, and test datasets from split files.

    This function loads CSV files created by the splitter module and
    creates TweetDataset instances for each split.

    Args:
        splits_dir: Directory containing train.csv, val.csv, test.csv
        tokenizer: HuggingFace tokenizer
        config: DataConfig instance
        load_test: Whether to load test set (might not have labels)

    Returns:
        Dictionary with 'train', 'val', and optionally 'test' datasets

    Raises:
        FileNotFoundError: If required split files are missing
    """
    splits_dir = Path(splits_dir)
    if not splits_dir.exists():
        raise FileNotFoundError(f"Splits directory not found: {splits_dir}")

    datasets = {}

    # Load training set (always has labels)
    train_path = splits_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Training split not found: {train_path}")
    datasets["train"] = load_dataset_from_csv(
        train_path, tokenizer, config, include_labels=True
    )

    # Load validation set (always has labels)
    val_path = splits_dir / "val.csv"
    if not val_path.exists():
        raise FileNotFoundError(f"Validation split not found: {val_path}")
    datasets["val"] = load_dataset_from_csv(
        val_path, tokenizer, config, include_labels=True
    )

    # Load test set if requested
    if load_test:
        test_path = splits_dir / "test.csv"
        if test_path.exists():
            # Test set might not have labels in production
            datasets["test"] = load_dataset_from_csv(
                test_path, tokenizer, config, include_labels=True
            )
        else:
            logger.warning(f"Test split not found: {test_path}")

    logger.info(
        f"Loaded datasets - Train: {len(datasets['train'])}, "
        f"Val: {len(datasets['val'])}, "
        f"Test: {len(datasets.get('test', []))}"
    )

    return datasets


def collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """
    Custom collate function for DataLoader batching.

    This function is typically not needed as HuggingFace Trainer handles
    collation automatically, but provided for custom training loops.

    Args:
        batch: List of items from TweetDataset

    Returns:
        Dictionary with batched tensors
    """
    # Stack all values for each key
    collated = {}
    for key in batch[0].keys():
        if key == "labels":
            # Labels are already tensors, just stack
            collated[key] = torch.stack([item[key] for item in batch])
        else:
            # Input tensors
            collated[key] = torch.stack([item[key] for item in batch])

    return collated
