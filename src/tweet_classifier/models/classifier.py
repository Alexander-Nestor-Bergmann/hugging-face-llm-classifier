"""
Tweet sentiment classifier model wrapper for HuggingFace transformers.

This module provides a TweetClassifier class that wraps HuggingFace transformer
models for 5-class sentiment classification of tweets. It handles model loading,
tokenizer initialization, and provides clean interfaces for training and inference.

The classifier supports the following sentiment classes:
    0: Extremely Negative
    1: Negative
    2: Neutral
    3: Positive
    4: Extremely Positive

Example:
    Basic usage:
        >>> from tweet_classifier.models.classifier import TweetClassifier
        >>> classifier = TweetClassifier()
        >>> prediction = classifier.predict("Great vaccine news today!")
        >>> print(f"Class: {prediction['label']}, conf: {prediction['confidence']:.2f}")

    Batch prediction:
        >>> texts = ["Terrible situation", "Good news!", "Just reporting facts"]
        >>> predictions = classifier.predict(texts)
        >>> for text, pred in zip(texts, predictions):
        ...     print(f"{text}: {pred['label']} ({pred['confidence']:.2f})")

    Getting probabilities:
        >>> probs = classifier.predict_proba("This vaccine works great!")
        >>> print(f"Probabilities: {probs}")  # [0.02, 0.05, 0.10, 0.60, 0.23]
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from tweet_classifier.config import ModelConfig
from tweet_classifier.constants import LABEL_TO_ID, SENTIMENT_LABELS

logger = logging.getLogger(__name__)


class TweetClassifier:
    """
    Wrapper class for HuggingFace transformer models for tweet sentiment classification.

    This class manages the lifecycle of a transformer model and its tokenizer,
    providing methods for loading, saving, and making predictions on tweet text.
    It handles the critical pad_token configuration and ensures proper device
    placement for efficient inference.

    Attributes:
        model_name: Name or path of the HuggingFace model
        num_labels: Number of classification labels (must be 5)
        config: Optional ModelConfig instance
        device: Device for model execution (cuda/cpu)
        model: The loaded transformer model
        tokenizer: The configured tokenizer
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 5,
        config: ModelConfig | None = None,
    ):
        """
        Initialize the TweetClassifier.

        Args:
            model_name: HuggingFace model identifier or local path
            num_labels: Number of classification labels (must be 5)
            config: Optional ModelConfig instance for configuration

        Raises:
            ValueError: If num_labels is not 5
        """
        # Store config attribute
        self.config: ModelConfig | None = config

        # Use config if provided, otherwise use parameters
        if config is not None:
            self.model_name = config.model_name
            self.num_labels = config.num_labels
            self.cache_dir = config.cache_dir
            self.max_length = config.max_length
        else:
            self.model_name = model_name
            self.num_labels = num_labels
            self.cache_dir = "models/cache"
            self.max_length = 128

        # Validate num_labels for 5-class classification
        if self.num_labels != 5:
            raise ValueError(
                f"num_labels must be 5 for 5-class sentiment classification, "
                f"got {self.num_labels}"
            )

        # Set up device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Initialize model and tokenizer as None
        self.model: PreTrainedModel | None = None
        self.tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast | None = None

        # Load model and tokenizer
        self.load_model()

    def load_model(self) -> PreTrainedModel:
        """
        Load the pre-trained model with proper configuration.

        This method loads a model from HuggingFace hub or local path,
        configures it for 5-class classification, and moves it to the
        appropriate device.

        Returns:
            The loaded and configured model

        Raises:
            Exception: If model loading fails
        """
        try:
            logger.info(f"Loading model: {self.model_name}")

            # Load model with configuration for 5 classes
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=self.num_labels,
                cache_dir=self.cache_dir,
                ignore_mismatched_sizes=True,  # Critical for changing num_labels
            )

            # Move model to device
            self.model = self.model.to(self.device)

            # Load and configure tokenizer
            self._initialize_tokenizer()

            logger.info(f"Model loaded successfully on {self.device}")
            return self.model

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _initialize_tokenizer(self) -> None:
        """
        Initialize and configure the tokenizer.

        This method loads the tokenizer and handles the critical pad_token
        configuration that prevents training/inference failures.
        """
        logger.info(f"Initializing tokenizer for {self.model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
        )

        # CRITICAL: Handle pad_token (Issue #1 from PROJECT_ROADMAP)
        if self.tokenizer.pad_token is None:
            logger.warning("Tokenizer has no pad_token. Setting pad_token = eos_token")
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Tokenizer initialized successfully")

    def predict(self, texts: str | list[str]) -> dict[str, Any] | list[dict[str, Any]]:
        """
        Make predictions on input text(s).

        Args:
            texts: Single text string or list of texts

        Returns:
            For single text: Dictionary with 'label', 'label_text', and 'confidence'
            For multiple texts: List of prediction dictionaries

        Raises:
            ValueError: If model or tokenizer not initialized
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be initialized")

        # Handle single text input
        single_input = isinstance(texts, str)
        text_list: list[str]
        if single_input:
            text_list = [texts]  # type: ignore
        else:
            text_list = texts  # type: ignore

        # Tokenize inputs
        inputs = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Make predictions
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits

            # Get predictions and confidence scores
            probs = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(logits, dim=-1)
            confidences = torch.max(probs, dim=-1).values

        # Convert to CPU and numpy
        predictions = predictions.cpu().numpy()
        confidences = confidences.cpu().numpy()

        # Format results
        results = []
        for pred, conf in zip(predictions, confidences, strict=False):
            results.append(
                {
                    "label": int(pred),
                    "label_text": SENTIMENT_LABELS[int(pred)],
                    "confidence": float(conf),
                }
            )

        return results[0] if single_input else results

    def predict_proba(self, texts: str | list[str]) -> np.ndarray:
        """
        Get probability distributions for all classes.

        Args:
            texts: Single text string or list of texts

        Returns:
            Array of shape (n_samples, 5) with probabilities for each class

        Raises:
            ValueError: If model or tokenizer not initialized
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be initialized")

        # Handle single text input
        single_input = isinstance(texts, str)
        text_list: list[str]
        if single_input:
            text_list = [texts]  # type: ignore
        else:
            text_list = texts  # type: ignore

        # Tokenize inputs
        inputs = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Get probabilities
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

        # Convert to numpy
        probs_array: np.ndarray = probs.cpu().numpy()

        return probs_array[0] if single_input else probs_array

    def save_model(self, save_path: str | Path) -> None:
        """
        Save the model and tokenizer to disk.

        Args:
            save_path: Directory path to save model and tokenizer

        Raises:
            ValueError: If model or tokenizer not initialized
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be initialized")

        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving model to {save_path}")

        # Save model
        self.model.save_pretrained(save_path)

        # Save tokenizer
        self.tokenizer.save_pretrained(save_path)

        logger.info("Model and tokenizer saved successfully")

    def load_from_checkpoint(self, checkpoint_path: str | Path) -> None:
        """
        Load a fine-tuned model from a checkpoint.

        Args:
            checkpoint_path: Path to the checkpoint directory

        Raises:
            FileNotFoundError: If checkpoint path doesn't exist
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading model from checkpoint: {checkpoint_path}")

        # Load model
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint_path,
            num_labels=self.num_labels,
        )
        self.model = self.model.to(self.device)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

        # Ensure pad_token is set (in case saved tokenizer doesn't have it)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Model loaded from checkpoint successfully")

    def get_tokenizer(self) -> PreTrainedTokenizer | PreTrainedTokenizerFast:
        """
        Get the configured tokenizer.

        Returns:
            The tokenizer instance

        Raises:
            ValueError: If tokenizer not initialized
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not initialized")
        return self.tokenizer

    def to(self, device: str | torch.device) -> "TweetClassifier":
        """
        Move model to specified device.

        Args:
            device: Target device ('cuda', 'cpu', or torch.device)

        Returns:
            Self for method chaining
        """
        if isinstance(device, str):
            device = torch.device(device)

        self.device = device
        if self.model is not None:
            self.model = self.model.to(device)

        logger.info(f"Model moved to {device}")
        return self

    def eval(self) -> None:
        """Set model to evaluation mode."""
        if self.model is not None:
            self.model.eval()

    def train(self) -> None:
        """Set model to training mode."""
        if self.model is not None:
            self.model.train()

    @property
    def label_map(self) -> dict[int, str]:
        """Get mapping from label IDs to label names."""
        return SENTIMENT_LABELS

    @property
    def reverse_label_map(self) -> dict[str, int]:
        """Get mapping from label names to label IDs."""
        return LABEL_TO_ID

    def __repr__(self) -> str:
        """String representation of the classifier."""
        return (
            f"TweetClassifier(model_name='{self.model_name}', "
            f"num_labels={self.num_labels}, device='{self.device}')"
        )


def create_classifier_from_config(config: ModelConfig) -> TweetClassifier:
    """
    Factory function to create a TweetClassifier from ModelConfig.

    Args:
        config: ModelConfig instance

    Returns:
        Configured TweetClassifier instance
    """
    return TweetClassifier(config=config)
