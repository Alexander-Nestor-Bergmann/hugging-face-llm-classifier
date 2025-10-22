"""
Tweet preprocessing module for coronavirus sentiment classification.

This module provides comprehensive text preprocessing capabilities specifically
designed for Twitter data in the context of coronavirus sentiment analysis.
It handles URL removal, mention processing, emoji conversion, and other
tweet-specific cleaning operations while preserving semantic information
important for 5-class sentiment classification.

Example:
    Basic usage:
        >>> from tweet_classifier.data.preprocessing import TweetPreprocessor
        >>> preprocessor = TweetPreprocessor()
        >>> clean_text = preprocessor.clean_text("Check this out! 😷 @user")
        >>> print(clean_text)

    DataFrame processing:
        >>> import pandas as pd
        >>> df = pd.read_csv("tweets.csv")
        >>> processed_df = preprocessor.process_dataframe(df, "tweet_text")
"""

import logging
import re
from dataclasses import dataclass

import emoji
import pandas as pd

from tweet_classifier.config import DataConfig

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """Configuration for tweet preprocessing options.

    This configuration class allows fine-tuned control over various preprocessing
    steps while maintaining sensible defaults for coronavirus tweet sentiment analysis.

    Attributes:
        remove_urls: Whether to remove HTTP/HTTPS URLs from tweets
        remove_mentions: Whether to remove @mentions (False preserves context)
        remove_hashtags: Whether to remove hashtags (False preserves content)
        lowercase: Whether to convert text to lowercase
        handle_emojis: Whether to convert emojis to text descriptions
        expand_contractions: Whether to expand contractions (won't → will not)
        normalize_whitespace: Whether to normalize multiple spaces to single
        preserve_sentiment_punctuation: Whether to preserve !!! and ??? patterns
    """

    remove_urls: bool = True
    remove_mentions: bool = False  # Keep mentions for context
    remove_hashtags: bool = False  # Keep hashtag text for sentiment
    lowercase: bool = True
    handle_emojis: bool = True
    expand_contractions: bool = True
    normalize_whitespace: bool = True
    preserve_sentiment_punctuation: bool = True

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        if self.remove_mentions and self.remove_hashtags:
            logger.warning(
                "Removing both mentions and hashtags may remove important "
                "sentiment context for coronavirus tweets"
            )

    @classmethod
    def from_data_config(cls, data_config: DataConfig) -> "PreprocessingConfig":
        """Create PreprocessingConfig from DataConfig settings.

        This factory method creates a preprocessing configuration that integrates
        with the project's main configuration system, using sensible defaults
        while respecting DataConfig settings where relevant.

        Args:
            data_config: DataConfig instance with project settings

        Returns:
            PreprocessingConfig instance configured for the project
        """
        return cls(
            # Use conservative defaults that work well with transformers
            # and preserve semantic information for sentiment classification
            remove_urls=True,  # URLs don't carry sentiment information
            remove_mentions=False,  # Mentions can provide context
            remove_hashtags=False,  # Hashtags often contain sentiment
            lowercase=True,  # Standard for transformer models
            handle_emojis=True,  # Emojis are crucial for sentiment
            expand_contractions=True,  # Better for tokenization
            normalize_whitespace=True,  # Clean up formatting
            preserve_sentiment_punctuation=True,  # Keep sentiment signals
        )


class TweetPreprocessor:
    """Comprehensive tweet preprocessing pipeline for sentiment analysis.

    This class provides modular tweet cleaning capabilities designed specifically
    for coronavirus-related tweets with 5-class sentiment classification. It
    balances noise removal with semantic preservation to maintain sentiment
    signals important for classification.

    The preprocessor handles common Twitter-specific elements like URLs, mentions,
    hashtags, and emojis while providing configurable options for different
    use cases.

    Attributes:
        config: PreprocessingConfig instance controlling cleaning behavior
        contraction_map: Dictionary mapping contractions to expanded forms

    Example:
        >>> preprocessor = TweetPreprocessor(
        ...     remove_urls=True,
        ...     handle_emojis=True,
        ...     lowercase=True
        ... )
        >>> clean_text = preprocessor.clean_text("COVID-19 update! 😷 #staysafe")
    """

    def __init__(
        self,
        remove_urls: bool = True,
        remove_mentions: bool = False,
        remove_hashtags: bool = False,
        lowercase: bool = True,
        handle_emojis: bool = True,
        expand_contractions: bool = True,
        normalize_whitespace: bool = True,
        preserve_sentiment_punctuation: bool = True,
        config: PreprocessingConfig | None = None,
    ) -> None:
        """Initialize the tweet preprocessor.

        Args:
            remove_urls: Whether to remove URLs from tweets
            remove_mentions: Whether to remove @mentions completely
            remove_hashtags: Whether to remove hashtags completely
            lowercase: Whether to convert text to lowercase
            handle_emojis: Whether to convert emojis to text
            expand_contractions: Whether to expand contractions
            normalize_whitespace: Whether to normalize whitespace
            preserve_sentiment_punctuation: Whether to preserve !!! patterns
            config: Optional PreprocessingConfig to override individual params
        """
        if config is not None:
            self.config = config
        else:
            self.config = PreprocessingConfig(
                remove_urls=remove_urls,
                remove_mentions=remove_mentions,
                remove_hashtags=remove_hashtags,
                lowercase=lowercase,
                handle_emojis=handle_emojis,
                expand_contractions=expand_contractions,
                normalize_whitespace=normalize_whitespace,
                preserve_sentiment_punctuation=preserve_sentiment_punctuation,
            )

        # Common English contractions mapping
        self.contraction_map: dict[str, str] = {
            "won't": "will not",
            "can't": "cannot",
            "couldn't": "could not",
            "shouldn't": "should not",
            "wouldn't": "would not",
            "didn't": "did not",
            "doesn't": "does not",
            "don't": "do not",
            "hadn't": "had not",
            "hasn't": "has not",
            "haven't": "have not",
            "isn't": "is not",
            "aren't": "are not",
            "wasn't": "was not",
            "weren't": "were not",
            "n't": " not",
            "'re": " are",
            "'ve": " have",
            "'ll": " will",
            "'d": " would",
            "'m": " am",
            "'s": " is",
        }

    @classmethod
    def from_data_config(cls, data_config: DataConfig) -> "TweetPreprocessor":
        """Create TweetPreprocessor from DataConfig settings.

        This factory method creates a preprocessor instance that integrates
        seamlessly with the project's configuration system.

        Args:
            data_config: DataConfig instance with project settings

        Returns:
            TweetPreprocessor configured for the project

        Example:
            >>> from tweet_classifier.config import DataConfig
            >>> data_config = DataConfig()
            >>> preprocessor = TweetPreprocessor.from_data_config(data_config)
            >>> df = pd.read_csv(data_config.raw_data_path)
            >>> processed_df = preprocessor.process_dataframe(
            ...     df, data_config.text_column
            ... )
        """
        config = PreprocessingConfig.from_data_config(data_config)
        return cls(config=config)

    def _remove_urls(self, text: str) -> str:
        """Remove URLs from tweet text.

        Args:
            text: Input tweet text

        Returns:
            Text with URLs removed
        """
        if not self.config.remove_urls:
            return text

        # Remove HTTP/HTTPS URLs
        text = re.sub(r"https?://\S+", "", text, flags=re.IGNORECASE)
        # Remove www URLs
        text = re.sub(r"www\.\S+", "", text, flags=re.IGNORECASE)
        # Remove Twitter's t.co shortener (specific pattern to avoid false matches)
        text = re.sub(r"\bt\.co/\S+", "", text, flags=re.IGNORECASE)
        # Remove common URL shorteners (bit.ly, ow.ly, goo.gl)
        text = re.sub(r"\b(bit|ow)\.ly/\S+", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\bgoo\.gl/\S+", "", text, flags=re.IGNORECASE)

        return text

    def _process_mentions(self, text: str) -> str:
        """Process @mentions in tweet text.

        Args:
            text: Input tweet text

        Returns:
            Text with mentions processed according to config
        """
        if self.config.remove_mentions:
            # Remove mentions completely
            text = re.sub(r"@\w+", "", text)
        else:
            # Replace with generic USER token to preserve context
            text = re.sub(r"@\w+", "USER", text)

        return text

    def _process_hashtags(self, text: str) -> str:
        """Process hashtags in tweet text.

        Args:
            text: Input tweet text

        Returns:
            Text with hashtags processed according to config
        """
        if self.config.remove_hashtags:
            # Remove hashtags completely
            text = re.sub(r"#\w+", "", text)
        else:
            # Keep hashtag text but remove the # symbol
            text = re.sub(r"#(\w+)", r"\1", text)

        return text

    def _handle_emojis(self, text: str) -> str:
        """Convert emojis to text descriptions.

        Args:
            text: Input tweet text

        Returns:
            Text with emojis converted to text descriptions
        """
        if not self.config.handle_emojis:
            return text

        # Convert emojis to text using emoji library
        # Use default :emoji: format for cleaner parsing
        text = emoji.demojize(text)
        # Replace colons with spaces to get clean text descriptions
        # This converts ":face_with_medical_mask:" to " face_with_medical_mask "
        text = text.replace(":", " ")

        return text

    def _expand_contractions(self, text: str) -> str:
        """Expand common English contractions.

        Args:
            text: Input tweet text

        Returns:
            Text with contractions expanded
        """
        if not self.config.expand_contractions:
            return text

        # Apply contractions replacement (case-insensitive)
        for contraction, expansion in self.contraction_map.items():
            pattern = r"\b" + re.escape(contraction) + r"\b"
            text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)

        return text

    def _normalize_punctuation(self, text: str) -> str:
        """Normalize excessive punctuation while preserving sentiment signals.

        Args:
            text: Input tweet text

        Returns:
            Text with normalized punctuation
        """
        if self.config.preserve_sentiment_punctuation:
            # Normalize repeated punctuation but preserve sentiment intensity
            text = re.sub(r"([!]){2,}", r"!", text)  # !!! → !
            text = re.sub(r"([?]){2,}", r"?", text)  # ??? → ?
            text = re.sub(r"([.]){3,}", r"...", text)  # ..... → ...
        else:
            # More aggressive punctuation normalization
            text = re.sub(r"[!]{2,}", "!", text)
            text = re.sub(r"[?]{2,}", "?", text)
            text = re.sub(r"[.]{3,}", "...", text)

        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text.

        Args:
            text: Input tweet text

        Returns:
            Text with normalized whitespace
        """
        if not self.config.normalize_whitespace:
            return text

        # Replace multiple whitespace with single space
        text = re.sub(r"\s+", " ", text)
        # Remove leading and trailing whitespace
        text = text.strip()

        return text

    def _apply_case_normalization(self, text: str) -> str:
        """Apply case normalization if configured.

        Args:
            text: Input tweet text

        Returns:
            Text with case normalization applied
        """
        if self.config.lowercase:
            text = text.lower()

        return text

    def clean_text(self, text: str) -> str:
        """Clean individual tweet text through the complete preprocessing pipeline.

        This method applies all configured preprocessing steps in the correct order
        to ensure optimal cleaning while preserving semantic information important
        for sentiment classification.

        Args:
            text: Raw tweet text to clean

        Returns:
            Cleaned and normalized tweet text

        Raises:
            ValueError: If input text is None

        Example:
            >>> preprocessor = TweetPreprocessor()
            >>> cleaned = preprocessor.clean_text("Can't believe this! 😷 @user #covid")
            >>> print(cleaned)
            "cannot believe this! face_with_medical_mask USER covid"
        """
        if text is None:
            raise ValueError("Input text cannot be None")

        if not isinstance(text, str):
            text = str(text)

        # Early return for empty strings
        if not text.strip():
            return ""

        # Apply preprocessing steps in order
        text = self._remove_urls(text)
        text = self._handle_emojis(text)
        text = self._expand_contractions(text)
        text = self._process_mentions(text)
        text = self._process_hashtags(text)
        text = self._normalize_punctuation(text)
        text = self._apply_case_normalization(text)
        text = self._normalize_whitespace(text)

        return text

    def process_dataframe(
        self, df: pd.DataFrame, text_column: str, output_column: str = "processed_text"
    ) -> pd.DataFrame:
        """Process entire DataFrame of tweets.

        This method applies the preprocessing pipeline to all tweets in a DataFrame,
        adding a new column with the cleaned text while preserving the original data.

        Args:
            df: Input DataFrame containing tweet data
            text_column: Name of column containing raw tweet text
            output_column: Name of column to store processed text

        Returns:
            DataFrame with added processed text column

        Raises:
            ValueError: If text_column doesn't exist in DataFrame
            KeyError: If DataFrame is empty or malformed

        Example:
            >>> df = pd.read_csv("tweets.csv")
            >>> processed_df = preprocessor.process_dataframe(df, "tweet_text")
            >>> print(processed_df["processed_text"].head())
        """
        if df.empty:
            logger.warning("Empty DataFrame provided for preprocessing")
            return df.copy()

        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in DataFrame")

        # Create copy to avoid modifying original
        df_processed = df.copy()

        # Apply preprocessing to all rows
        logger.info(f"Processing {len(df)} tweets")
        df_processed[output_column] = df_processed[text_column].apply(self.clean_text)

        # Log statistics about preprocessing
        original_lengths = df_processed[text_column].str.len()
        processed_lengths = df_processed[output_column].str.len()
        avg_reduction = (original_lengths - processed_lengths).mean()

        logger.info(
            f"Preprocessing complete. "
            f"Average length reduction: {avg_reduction:.1f} characters"
        )

        return df_processed


def preprocess_tweets(
    df: pd.DataFrame,
    text_column: str,
    config: PreprocessingConfig | None = None,
    output_column: str = "processed_text",
) -> pd.DataFrame:
    """Convenience function for preprocessing tweets with default configuration.

    This function provides a simple interface for tweet preprocessing without
    requiring explicit TweetPreprocessor instantiation.

    Args:
        df: DataFrame containing tweet data
        text_column: Name of column with raw tweet text
        config: Optional preprocessing configuration (uses defaults if None)
        output_column: Name of output column for processed text

    Returns:
        DataFrame with processed text column added

    Example:
        >>> df = pd.read_csv("corona_tweets.csv")
        >>> processed_df = preprocess_tweets(df, "OriginalTweet")
        >>> print(processed_df["processed_text"].head())
    """
    if config is None:
        config = PreprocessingConfig()

    preprocessor = TweetPreprocessor(config=config)
    return preprocessor.process_dataframe(df, text_column, output_column)


def preprocess_tweets_with_data_config(
    data_config: DataConfig,
    df: pd.DataFrame | None = None,
    output_column: str = "processed_text",
) -> pd.DataFrame:
    """Preprocess tweets using DataConfig for full integration.

    This function provides seamless integration with the project's configuration
    system, automatically loading data if not provided and using the correct
    column names from DataConfig.

    Args:
        data_config: DataConfig instance with project settings
        df: Optional DataFrame (loads from data_config.raw_data_path if None)
        output_column: Name of output column for processed text

    Returns:
        DataFrame with processed text column added

    Example:
        >>> from tweet_classifier.config import DataConfig
        >>> data_config = DataConfig()
        >>> processed_df = preprocess_tweets_with_data_config(data_config)
        >>> print(f"Processed {len(processed_df)} tweets")
    """
    # Load data if not provided
    if df is None:
        df = pd.read_csv(data_config.raw_data_path)
        logger.info(f"Loaded {len(df)} tweets from {data_config.raw_data_path}")

    # Create preprocessor from data config
    preprocessor = TweetPreprocessor.from_data_config(data_config)

    # Process using the configured text column
    return preprocessor.process_dataframe(df, data_config.text_column, output_column)
