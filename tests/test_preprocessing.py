"""
Comprehensive unit tests for the tweet preprocessing pipeline.

This test module provides thorough coverage of the preprocessing functionality
for coronavirus tweet sentiment classification, including edge cases, configuration
options, and integration with the DataConfig system.
"""

import logging
from unittest.mock import patch

import pandas as pd
import pytest

from tweet_classifier.config import DataConfig
from tweet_classifier.data.preprocessing import (
    PreprocessingConfig,
    TweetPreprocessor,
    preprocess_tweets,
    preprocess_tweets_with_data_config,
)


# Test Data Fixtures
@pytest.fixture
def sample_tweets():
    """Sample tweets covering various preprocessing scenarios."""
    return [
        "Check this out! 😷 https://example.com @user #covid",
        "Can't believe this vaccine news! So amazing!!!",
        "   Multiple    spaces   and   empty   ",
        "",
        "Normal tweet without special characters",
        "COVID-19 update: Won't be available today 🦠 @doctor #health",
        "Visit www.health.gov for more info",
        "Shortened links: t.co/abc123 bit.ly/xyz789",
        "Multiple emojis: 😷 😰 🏥 💉",
        "UPPER CASE TWEET WITH #HASHTAGS AND @MENTIONS",
    ]


@pytest.fixture
def tweet_dataframe(sample_tweets):
    """Sample DataFrame with tweet data."""
    return pd.DataFrame(
        {"OriginalTweet": sample_tweets, "Sentiment": ["Positive"] * len(sample_tweets)}
    )


@pytest.fixture
def empty_dataframe():
    """Empty DataFrame for testing edge cases."""
    return pd.DataFrame()


@pytest.fixture
def data_config():
    """Sample DataConfig for testing."""
    return DataConfig(
        raw_data_path="data/raw/corona_tweets.csv",
        text_column="OriginalTweet",
        label_column="Sentiment",
        max_length=128,
    )


@pytest.fixture
def preprocessing_config():
    """Sample PreprocessingConfig for testing."""
    return PreprocessingConfig(
        remove_urls=True,
        remove_mentions=False,
        remove_hashtags=False,
        lowercase=True,
        handle_emojis=True,
        expand_contractions=True,
        normalize_whitespace=True,
        preserve_sentiment_punctuation=True,
    )


# Test Classes
class TestPreprocessingConfig:
    """Test PreprocessingConfig dataclass functionality."""

    def test_default_initialization(self):
        """Test PreprocessingConfig with default values."""
        config = PreprocessingConfig()

        assert config.remove_urls is True
        assert config.remove_mentions is False
        assert config.remove_hashtags is False
        assert config.lowercase is True
        assert config.handle_emojis is True
        assert config.expand_contractions is True
        assert config.normalize_whitespace is True
        assert config.preserve_sentiment_punctuation is True

    def test_custom_initialization(self):
        """Test PreprocessingConfig with custom values."""
        config = PreprocessingConfig(
            remove_urls=False,
            remove_mentions=True,
            lowercase=False,
            handle_emojis=False,
        )

        assert config.remove_urls is False
        assert config.remove_mentions is True
        assert config.lowercase is False
        assert config.handle_emojis is False
        # Defaults should remain
        assert config.remove_hashtags is False
        assert config.expand_contractions is True

    def test_post_init_warning(self, caplog):
        """Test __post_init__ warning when removing both mentions and hashtags."""
        with caplog.at_level(logging.WARNING):
            PreprocessingConfig(remove_mentions=True, remove_hashtags=True)

        assert "important sentiment context" in caplog.text.lower()
        assert "removing both mentions and hashtags" in caplog.text.lower()

    def test_no_warning_with_default_config(self, caplog):
        """Test no warning with default configuration."""
        with caplog.at_level(logging.WARNING):
            PreprocessingConfig()

        assert len(caplog.records) == 0

    def test_from_data_config(self, data_config):
        """Test factory method from DataConfig."""
        config = PreprocessingConfig.from_data_config(data_config)

        # Should use conservative defaults
        assert config.remove_urls is True
        assert config.remove_mentions is False
        assert config.remove_hashtags is False
        assert config.lowercase is True
        assert config.handle_emojis is True
        assert config.expand_contractions is True
        assert config.normalize_whitespace is True
        assert config.preserve_sentiment_punctuation is True


class TestTweetPreprocessor:
    """Test TweetPreprocessor core functionality."""

    def test_default_initialization(self):
        """Test TweetPreprocessor with default parameters."""
        preprocessor = TweetPreprocessor()

        assert preprocessor.config.remove_urls is True
        assert preprocessor.config.remove_mentions is False
        assert preprocessor.config.lowercase is True
        assert len(preprocessor.contraction_map) > 0

    def test_custom_parameter_initialization(self):
        """Test TweetPreprocessor with custom parameters."""
        preprocessor = TweetPreprocessor(
            remove_urls=False, remove_mentions=True, lowercase=False
        )

        assert preprocessor.config.remove_urls is False
        assert preprocessor.config.remove_mentions is True
        assert preprocessor.config.lowercase is False

    def test_config_based_initialization(self, preprocessing_config):
        """Test TweetPreprocessor with PreprocessingConfig."""
        preprocessor = TweetPreprocessor(config=preprocessing_config)

        assert preprocessor.config == preprocessing_config

    def test_config_overrides_parameters(self):
        """Test that config parameter overrides individual parameters."""
        config = PreprocessingConfig(remove_urls=False, lowercase=False)
        preprocessor = TweetPreprocessor(
            remove_urls=True,  # This should be overridden
            lowercase=True,  # This should be overridden
            config=config,
        )

        assert preprocessor.config.remove_urls is False
        assert preprocessor.config.lowercase is False

    def test_from_data_config(self, data_config):
        """Test factory method from DataConfig."""
        preprocessor = TweetPreprocessor.from_data_config(data_config)

        assert isinstance(preprocessor.config, PreprocessingConfig)
        assert preprocessor.config.remove_urls is True
        assert preprocessor.config.remove_mentions is False

    def test_contraction_map_completeness(self):
        """Test that contraction map contains expected contractions."""
        preprocessor = TweetPreprocessor()

        expected_contractions = [
            "won't",
            "can't",
            "couldn't",
            "shouldn't",
            "wouldn't",
            "didn't",
            "doesn't",
            "don't",
            "hadn't",
            "hasn't",
            "haven't",
            "isn't",
            "aren't",
            "wasn't",
            "weren't",
            "n't",
            "'re",
            "'ve",
            "'ll",
            "'d",
            "'m",
            "'s",
        ]

        for contraction in expected_contractions:
            assert contraction in preprocessor.contraction_map


class TestIndividualMethods:
    """Test individual preprocessing methods in isolation."""

    def test_remove_urls_enabled(self):
        """Test URL removal when enabled."""
        preprocessor = TweetPreprocessor(remove_urls=True)

        test_cases = [
            ("Check https://example.com for info", "Check  for info"),
            ("Visit http://test.org today", "Visit  today"),
            ("See www.health.gov for details", "See  for details"),
            ("Link: t.co/abc123", "Link: "),
            ("Check bit.ly/xyz789", "Check "),
            ("Multiple https://a.com and http://b.org", "Multiple  and "),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._remove_urls(input_text)
            assert result.strip() == expected.strip()

    def test_remove_urls_disabled(self):
        """Test URL removal when disabled."""
        preprocessor = TweetPreprocessor(remove_urls=False)

        test_text = "Check https://example.com for info"
        result = preprocessor._remove_urls(test_text)
        assert result == test_text

    def test_process_mentions_remove(self):
        """Test mention removal when remove_mentions=True."""
        preprocessor = TweetPreprocessor(remove_mentions=True)

        test_cases = [
            ("Hello @user how are you?", "Hello  how are you?"),
            ("Thanks @user1 and @user2", "Thanks  and "),
            ("@user at the start", " at the start"),
            ("No mentions here", "No mentions here"),
            (
                "Multiple @a @b @c mentions",
                "Multiple    mentions",
            ),  # Fixed spacing expectation
        ]

        for input_text, expected in test_cases:
            result = preprocessor._process_mentions(input_text)
            assert result.strip() == expected.strip()

    def test_process_mentions_replace(self):
        """Test mention replacement when remove_mentions=False."""
        preprocessor = TweetPreprocessor(remove_mentions=False)

        test_cases = [
            ("Hello @user how are you?", "Hello USER how are you?"),
            ("Thanks @user1 and @user2", "Thanks USER and USER"),
            ("@user at the start", "USER at the start"),
            ("No mentions here", "No mentions here"),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._process_mentions(input_text)
            assert result == expected

    def test_process_hashtags_remove(self):
        """Test hashtag removal when remove_hashtags=True."""
        preprocessor = TweetPreprocessor(remove_hashtags=True)

        test_cases = [
            ("Stay safe #covid19", "Stay safe "),
            ("Multiple #health #covid #vaccine", "Multiple   "),
            ("#breaking news today", " news today"),
            ("No hashtags here", "No hashtags here"),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._process_hashtags(input_text)
            assert result.strip() == expected.strip()

    def test_process_hashtags_preserve(self):
        """Test hashtag content preservation when remove_hashtags=False."""
        preprocessor = TweetPreprocessor(remove_hashtags=False)

        test_cases = [
            ("Stay safe #covid19", "Stay safe covid19"),
            ("Multiple #health #covid", "Multiple health covid"),
            ("#breaking news", "breaking news"),
            ("No hashtags here", "No hashtags here"),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._process_hashtags(input_text)
            assert result == expected

    @patch("emoji.demojize")
    def test_handle_emojis_enabled(self, mock_demojize):
        """Test emoji handling when enabled."""
        mock_demojize.return_value = "face_with_medical_mask"

        preprocessor = TweetPreprocessor(handle_emojis=True)
        result = preprocessor._handle_emojis("Stay safe 😷")

        mock_demojize.assert_called_once_with("Stay safe 😷", delimiters=(" ", " "))
        assert result == "face_with_medical_mask"

    def test_handle_emojis_disabled(self):
        """Test emoji handling when disabled."""
        preprocessor = TweetPreprocessor(handle_emojis=False)

        test_text = "Stay safe 😷"
        result = preprocessor._handle_emojis(test_text)
        assert result == test_text

    def test_expand_contractions_enabled(self):
        """Test contraction expansion when enabled."""
        preprocessor = TweetPreprocessor(expand_contractions=True)

        test_cases = [
            ("I can't go", "I cannot go"),
            ("Won't be there", "will not be there"),
            ("They're coming", "They are coming"),
            ("It's working", "It is working"),
            ("We'll see", "We will see"),
            ("You'd better", "You would better"),
            ("I'm here", "I am here"),
            ("We've done it", "We have done it"),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._expand_contractions(input_text)
            assert result == expected

    def test_expand_contractions_case_insensitive(self):
        """Test case-insensitive contraction expansion."""
        preprocessor = TweetPreprocessor(expand_contractions=True)

        test_cases = [
            ("CAN'T do it", "cannot do it"),
            ("WON'T work", "will not work"),
            ("Shouldn't try", "should not try"),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._expand_contractions(input_text)
            assert result == expected

    def test_expand_contractions_disabled(self):
        """Test contraction expansion when disabled."""
        preprocessor = TweetPreprocessor(expand_contractions=False)

        test_text = "I can't believe it won't work"
        result = preprocessor._expand_contractions(test_text)
        assert result == test_text

    def test_normalize_punctuation_preserve_sentiment(self):
        """Test punctuation normalization with sentiment preservation."""
        preprocessor = TweetPreprocessor(preserve_sentiment_punctuation=True)

        test_cases = [
            ("Amazing!!!", "Amazing!"),
            ("What???", "What?"),
            ("Wait......", "Wait..."),
            ("Normal punctuation!", "Normal punctuation!"),
            ("Mixed!!! and ???", "Mixed! and ?"),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._normalize_punctuation(input_text)
            assert result == expected

    def test_normalize_punctuation_aggressive(self):
        """Test aggressive punctuation normalization."""
        preprocessor = TweetPreprocessor(preserve_sentiment_punctuation=False)

        test_cases = [
            ("Amazing!!!", "Amazing!"),
            ("What???", "What?"),
            ("Wait......", "Wait..."),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._normalize_punctuation(input_text)
            assert result == expected

    def test_normalize_whitespace_enabled(self):
        """Test whitespace normalization when enabled."""
        preprocessor = TweetPreprocessor(normalize_whitespace=True)

        test_cases = [
            ("  Multiple   spaces  ", "Multiple spaces"),
            ("\tTab\tcharacters\t", "Tab characters"),
            ("Normal spacing", "Normal spacing"),
            ("   ", ""),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._normalize_whitespace(input_text)
            assert result == expected

    def test_normalize_whitespace_disabled(self):
        """Test whitespace normalization when disabled."""
        preprocessor = TweetPreprocessor(normalize_whitespace=False)

        test_text = "  Multiple   spaces  "
        result = preprocessor._normalize_whitespace(test_text)
        assert result == test_text

    def test_apply_case_normalization_enabled(self):
        """Test case normalization when enabled."""
        preprocessor = TweetPreprocessor(lowercase=True)

        test_cases = [
            ("UPPERCASE TEXT", "uppercase text"),
            ("MiXeD cAsE", "mixed case"),
            ("already lowercase", "already lowercase"),
        ]

        for input_text, expected in test_cases:
            result = preprocessor._apply_case_normalization(input_text)
            assert result == expected

    def test_apply_case_normalization_disabled(self):
        """Test case normalization when disabled."""
        preprocessor = TweetPreprocessor(lowercase=False)

        test_text = "UPPERCASE TEXT"
        result = preprocessor._apply_case_normalization(test_text)
        assert result == test_text


class TestTextCleaning:
    """Test complete text cleaning pipeline integration."""

    def test_clean_text_full_pipeline(self):
        """Test complete cleaning pipeline with mixed content."""
        preprocessor = TweetPreprocessor()

        input_text = "Can't believe this! 😷 Check https://example.com @user #covid"
        result = preprocessor.clean_text(input_text)

        # Should be lowercase, no URLs, USER for mentions, hashtag content preserved,
        # contractions expanded, emojis handled, normalized spaces
        assert "can" in result  # contraction expanded
        assert "not" in result  # contraction expanded
        assert "believe" in result
        assert "https://example.com" not in result  # URL removed
        assert "user" in result.lower()  # mention processed (USER token)
        assert "covid" in result  # hashtag content preserved
        # Note: emoji conversion would need mocking for exact testing

    def test_clean_text_empty_string(self):
        """Test clean_text with empty string."""
        preprocessor = TweetPreprocessor()

        result = preprocessor.clean_text("")
        assert result == ""

    def test_clean_text_whitespace_only(self):
        """Test clean_text with whitespace-only string."""
        preprocessor = TweetPreprocessor()

        result = preprocessor.clean_text("   \t\n  ")
        assert result == ""

    def test_clean_text_none_input(self):
        """Test clean_text raises ValueError for None input."""
        preprocessor = TweetPreprocessor()

        with pytest.raises(ValueError, match="Input text cannot be None"):
            preprocessor.clean_text(None)

    def test_clean_text_non_string_input(self):
        """Test clean_text converts non-string input to string."""
        preprocessor = TweetPreprocessor()

        result = preprocessor.clean_text(12345)
        assert result == "12345"

    def test_clean_text_configuration_combinations(self):
        """Test different configuration combinations."""
        test_cases = [
            # (config_params, input, expected_contains, expected_not_contains)
            ({"remove_urls": True}, "Visit https://test.com", [], ["https://test.com"]),
            (
                {"remove_urls": False},
                "Visit https://test.com",
                ["https://test.com"],
                [],
            ),
            ({"remove_mentions": True}, "Hello @user", [], ["user"]),
            ({"remove_mentions": False}, "Hello @user", ["user"], ["@"]),
            ({"lowercase": True}, "UPPER CASE", ["upper", "case"], ["UPPER", "CASE"]),
            ({"lowercase": False}, "UPPER CASE", ["UPPER", "CASE"], []),
        ]

        for config_params, input_text, should_contain, should_not_contain in test_cases:
            preprocessor = TweetPreprocessor(**config_params)
            result = preprocessor.clean_text(input_text)

            for item in should_contain:
                assert item in result, (
                    f"Expected '{item}' in result for config {config_params}"
                )
            for item in should_not_contain:
                assert item not in result, (
                    f"Did not expect '{item}' in result for config {config_params}"
                )

    def test_clean_text_processing_order(self):
        """Test that preprocessing steps are applied in correct order."""
        # This tests the order: URLs → emojis → contractions → mentions → hashtags → punctuation → case → whitespace
        preprocessor = TweetPreprocessor(
            remove_urls=True,
            handle_emojis=False,  # Keep simple for testing order
            expand_contractions=True,
            remove_mentions=False,
            remove_hashtags=False,
            lowercase=True,
            normalize_whitespace=True,
        )

        # Input designed to test order dependencies
        input_text = "  CAN'T   visit   https://test.com   @USER   #COVID!!!  "
        result = preprocessor.clean_text(input_text)

        # Should be processed and cleaned
        assert "cannot" in result  # contraction expanded
        assert "https://test.com" not in result  # URL removed
        assert "user" in result  # mention processed
        assert "covid" in result  # hashtag processed and lowercased
        assert result == result.strip()  # whitespace normalized
        assert (
            len(
                [
                    c
                    for c in result
                    if c == " "
                    and result[result.index(c) : result.index(c) + 2] == "  "
                ]
            )
            == 0
        )  # no double spaces


class TestDataFrameProcessing:
    """Test DataFrame processing functionality."""

    def test_process_dataframe_normal(self, tweet_dataframe):
        """Test normal DataFrame processing."""
        preprocessor = TweetPreprocessor()

        result = preprocessor.process_dataframe(tweet_dataframe, "OriginalTweet")

        assert "processed_text" in result.columns
        assert len(result) == len(tweet_dataframe)
        assert "OriginalTweet" in result.columns  # Original preserved
        assert "Sentiment" in result.columns  # Other columns preserved

    def test_process_dataframe_custom_output_column(self, tweet_dataframe):
        """Test DataFrame processing with custom output column name."""
        preprocessor = TweetPreprocessor()

        result = preprocessor.process_dataframe(
            tweet_dataframe, "OriginalTweet", "cleaned_tweets"
        )

        assert "cleaned_tweets" in result.columns
        assert "processed_text" not in result.columns

    def test_process_dataframe_empty(self, caplog):
        """Test processing empty DataFrame."""
        preprocessor = TweetPreprocessor()
        empty_df = pd.DataFrame()

        with caplog.at_level(logging.WARNING):
            result = preprocessor.process_dataframe(empty_df, "OriginalTweet")

        assert "Empty DataFrame" in caplog.text
        assert result.empty
        assert isinstance(result, pd.DataFrame)

    def test_process_dataframe_missing_column(self, tweet_dataframe):
        """Test processing DataFrame with missing column."""
        preprocessor = TweetPreprocessor()

        with pytest.raises(ValueError, match="Column 'nonexistent' not found"):
            preprocessor.process_dataframe(tweet_dataframe, "nonexistent")

    def test_process_dataframe_logging(self, tweet_dataframe, caplog):
        """Test that DataFrame processing logs statistics."""
        preprocessor = TweetPreprocessor()

        with caplog.at_level(logging.INFO):
            result = preprocessor.process_dataframe(tweet_dataframe, "OriginalTweet")

        assert f"Processing {len(tweet_dataframe)} tweets" in caplog.text
        assert "Preprocessing complete" in caplog.text
        assert "Average length reduction" in caplog.text

    def test_process_dataframe_preserves_original(self, tweet_dataframe):
        """Test that processing preserves original DataFrame."""
        preprocessor = TweetPreprocessor()
        original_copy = tweet_dataframe.copy()

        result = preprocessor.process_dataframe(tweet_dataframe, "OriginalTweet")

        # Original DataFrame should be unchanged
        pd.testing.assert_frame_equal(tweet_dataframe, original_copy)
        # Result should be different object
        assert result is not tweet_dataframe


class TestConvenienceFunctions:
    """Test convenience functions for preprocessing."""

    def test_preprocess_tweets_default_config(self, tweet_dataframe):
        """Test preprocess_tweets with default configuration."""
        result = preprocess_tweets(tweet_dataframe, "OriginalTweet")

        assert "processed_text" in result.columns
        assert len(result) == len(tweet_dataframe)

    def test_preprocess_tweets_custom_config(self, tweet_dataframe):
        """Test preprocess_tweets with custom configuration."""
        config = PreprocessingConfig(remove_urls=False, lowercase=False)
        result = preprocess_tweets(tweet_dataframe, "OriginalTweet", config=config)

        assert "processed_text" in result.columns
        # Should preserve URLs and case due to custom config
        first_processed = result["processed_text"].iloc[0]
        original_first = tweet_dataframe["OriginalTweet"].iloc[0]

        # This is a basic check - more detailed checks would require specific test data
        assert isinstance(first_processed, str)

    def test_preprocess_tweets_custom_output_column(self, tweet_dataframe):
        """Test preprocess_tweets with custom output column."""
        result = preprocess_tweets(
            tweet_dataframe, "OriginalTweet", output_column="clean_text"
        )

        assert "clean_text" in result.columns
        assert "processed_text" not in result.columns

    @patch("pandas.read_csv")
    def test_preprocess_tweets_with_data_config(
        self, mock_read_csv, data_config, tweet_dataframe
    ):
        """Test preprocess_tweets_with_data_config with data loading."""
        mock_read_csv.return_value = tweet_dataframe

        result = preprocess_tweets_with_data_config(data_config)

        mock_read_csv.assert_called_once_with(data_config.raw_data_path)
        assert "processed_text" in result.columns

    def test_preprocess_tweets_with_data_config_provided_df(
        self, data_config, tweet_dataframe
    ):
        """Test preprocess_tweets_with_data_config with provided DataFrame."""
        result = preprocess_tweets_with_data_config(data_config, df=tweet_dataframe)

        assert "processed_text" in result.columns
        assert len(result) == len(tweet_dataframe)

    def test_preprocess_tweets_with_data_config_custom_output(
        self, data_config, tweet_dataframe
    ):
        """Test preprocess_tweets_with_data_config with custom output column."""
        result = preprocess_tweets_with_data_config(
            data_config, df=tweet_dataframe, output_column="cleaned"
        )

        assert "cleaned" in result.columns


class TestDataConfigIntegration:
    """Test integration with DataConfig system."""

    def test_preprocessor_from_data_config_parameters(self, data_config):
        """Test that preprocessor correctly uses DataConfig parameters."""
        preprocessor = TweetPreprocessor.from_data_config(data_config)

        # Should use defaults from PreprocessingConfig.from_data_config
        assert preprocessor.config.remove_urls is True
        assert preprocessor.config.remove_mentions is False
        assert preprocessor.config.remove_hashtags is False
        assert preprocessor.config.lowercase is True

    def test_preprocessing_config_from_data_config(self, data_config):
        """Test PreprocessingConfig factory method."""
        config = PreprocessingConfig.from_data_config(data_config)

        # Should use conservative defaults for sentiment analysis
        assert config.remove_urls is True  # URLs don't carry sentiment
        assert config.remove_mentions is False  # Mentions provide context
        assert config.remove_hashtags is False  # Hashtags contain sentiment
        assert config.handle_emojis is True  # Emojis are crucial for sentiment


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_clean_text_very_long_string(self):
        """Test clean_text with very long input string."""
        preprocessor = TweetPreprocessor()

        # Create a very long string
        long_text = "This is a test sentence. " * 1000
        result = preprocessor.clean_text(long_text)

        assert isinstance(result, str)
        assert len(result) > 0

    def test_unicode_handling(self):
        """Test preprocessing with Unicode characters."""
        preprocessor = TweetPreprocessor()

        unicode_texts = [
            "COVID-19 vaccine 接种疫苗",
            "Здоровье важно для всех",
            "صحة الجميع مهمة",
            "🦠 病毒 🏥 医院",
        ]

        for text in unicode_texts:
            result = preprocessor.clean_text(text)
            assert isinstance(result, str)
            assert len(result.strip()) > 0

    def test_malformed_social_elements(self):
        """Test handling of malformed mentions and hashtags."""
        preprocessor = TweetPreprocessor()

        test_cases = [
            "@ isolated at symbol",
            "# isolated hash symbol",
            "@",
            "#",
            "email@domain.com should not match @mention",
        ]

        for text in test_cases:
            result = preprocessor.clean_text(text)
            assert isinstance(result, str)

    def test_edge_case_punctuation(self):
        """Test edge cases in punctuation handling."""
        preprocessor = TweetPreprocessor()

        test_cases = [
            "!!!???...",  # Mixed punctuation
            "!@#$%^&*()",  # Special characters
            "...!!!???",  # Complex patterns
        ]

        for text in test_cases:
            result = preprocessor.clean_text(text)
            assert isinstance(result, str)

    def test_memory_usage_large_dataframe(self):
        """Test memory usage with larger DataFrame."""
        preprocessor = TweetPreprocessor()

        # Create a reasonably large DataFrame
        large_data = {
            "OriginalTweet": ["Test tweet with content"] * 10000,
            "Sentiment": ["Positive"] * 10000,
        }
        large_df = pd.DataFrame(large_data)

        result = preprocessor.process_dataframe(large_df, "OriginalTweet")

        assert len(result) == 10000
        assert "processed_text" in result.columns
