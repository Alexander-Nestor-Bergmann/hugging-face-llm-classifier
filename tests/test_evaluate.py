"""
Unit tests for the evaluation script.

This module tests the core functions of the evaluation script to ensure
proper model loading, data processing, metrics computation, and result saving.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.evaluate import (
    compute_evaluation_metrics,
    create_config_objects,
    create_parser,
    create_test_dataset,
    get_optimal_batch_size,
    load_test_data,
    load_training_config,
    resolve_model_path,
    save_evaluation_results,
)


class TestArgumentParser:
    """Test argument parser functionality."""

    def test_create_parser(self):
        """Test parser creation with all arguments."""
        parser = create_parser()

        # Test with minimal required arguments
        args = parser.parse_args(["--model-path", "test_model"])
        assert args.model_path == "test_model"
        assert args.test_data is None
        assert args.output_dir == "./evaluation_results"
        assert args.batch_size is None
        assert args.device is None
        assert args.save_predictions is False
        assert args.generate_plots is False
        assert args.log_level == "INFO"

    def test_parser_with_all_options(self):
        """Test parser with all options."""
        parser = create_parser()
        args = parser.parse_args(
            [
                "--model-path",
                "test_model",
                "--test-data",
                "test_data.csv",
                "--output-dir",
                "custom_output",
                "--batch-size",
                "64",
                "--device",
                "cuda",
                "--save-predictions",
                "--generate-plots",
                "--log-level",
                "DEBUG",
            ]
        )

        assert args.model_path == "test_model"
        assert args.test_data == "test_data.csv"
        assert args.output_dir == "custom_output"
        assert args.batch_size == 64
        assert args.device == "cuda"
        assert args.save_predictions is True
        assert args.generate_plots is True
        assert args.log_level == "DEBUG"


class TestModelPathResolution:
    """Test model path resolution and validation."""

    def test_resolve_model_path_existing(self):
        """Test resolving existing model path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model"
            model_path.mkdir()

            resolved = resolve_model_path(str(model_path))
            assert resolved.exists()
            assert resolved.is_dir()
            assert resolved.is_absolute()

    def test_resolve_model_path_relative(self):
        """Test resolving relative model path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Change to temp directory context
            original_cwd = Path.cwd()
            try:
                import os

                os.chdir(tmpdir)

                model_path = Path("model")
                model_path.mkdir()

                resolved = resolve_model_path("model")
                assert resolved.exists()
                assert resolved.is_absolute()
            finally:
                os.chdir(original_cwd)

    def test_resolve_model_path_not_found(self):
        """Test error when model path doesn't exist."""
        with pytest.raises(FileNotFoundError, match="Model path not found"):
            resolve_model_path("/nonexistent/path")

    def test_resolve_model_path_not_directory(self):
        """Test error when model path is not a directory."""
        with tempfile.NamedTemporaryFile() as tmp_file:
            with pytest.raises(
                FileNotFoundError, match="Model path must be a directory"
            ):
                resolve_model_path(tmp_file.name)


class TestConfigurationLoading:
    """Test configuration loading and processing."""

    def test_load_training_config_success(self):
        """Test successful config loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir)
            config_file = model_path / "training_config.json"

            config_data = {
                "data_config": {"max_length": 128, "batch_size": 32},
                "model_config": {"num_labels": 5, "model_name": "test-model"},
                "training_config": {"num_epochs": 3, "learning_rate": 2e-5},
            }

            with open(config_file, "w") as f:
                json.dump(config_data, f)

            result = load_training_config(model_path)
            assert result == config_data

    def test_load_training_config_not_found(self):
        """Test error when config file not found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir)

            with pytest.raises(
                FileNotFoundError, match="Training configuration not found"
            ):
                load_training_config(model_path)

    def test_create_config_objects(self):
        """Test creating config objects from dictionary."""
        config_data = {
            "data_config": {
                "max_length": 128,
                "batch_size": 32,
                "raw_data_path": "test.csv",
            },
            "model_config": {"num_labels": 5, "model_name": "distilbert-base-uncased"},
            "training_config": {"num_epochs": 3, "learning_rate": 2e-5},
        }

        data_config, model_config, training_config = create_config_objects(config_data)

        assert data_config.max_length == 128
        assert data_config.batch_size == 32
        assert model_config.num_labels == 5
        assert model_config.model_name == "distilbert-base-uncased"
        assert training_config.num_epochs == 3
        assert training_config.learning_rate == 2e-5


class TestBatchSizeOptimization:
    """Test batch size optimization logic."""

    def test_get_optimal_batch_size_user_specified(self):
        """Test using user-specified batch size."""
        device = torch.device("cpu")
        batch_size = get_optimal_batch_size(device, user_batch_size=128)
        assert batch_size == 128

    def test_get_optimal_batch_size_cpu(self):
        """Test auto batch size for CPU."""
        device = torch.device("cpu")
        batch_size = get_optimal_batch_size(device)
        assert batch_size == 16

    @patch("torch.cuda.get_device_properties")
    def test_get_optimal_batch_size_cuda_high_memory(self, mock_props):
        """Test auto batch size for high-memory GPU."""
        mock_device_props = MagicMock()
        mock_device_props.total_memory = 8 * 1024**3  # 8GB
        mock_props.return_value = mock_device_props

        device = torch.device("cuda")
        batch_size = get_optimal_batch_size(device)
        assert batch_size == 64

    @patch("torch.cuda.get_device_properties")
    def test_get_optimal_batch_size_cuda_low_memory(self, mock_props):
        """Test auto batch size for low-memory GPU."""
        mock_device_props = MagicMock()
        mock_device_props.total_memory = 2 * 1024**3  # 2GB
        mock_props.return_value = mock_device_props

        device = torch.device("cuda")
        batch_size = get_optimal_batch_size(device)
        assert batch_size == 16


class TestDataLoading:
    """Test data loading and preprocessing."""

    def test_load_test_data_with_labels(self):
        """Test loading test data with labels."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            test_data = pd.DataFrame(
                {
                    "OriginalTweet": ["Great news!", "Bad news!", "Okay news."],
                    "Sentiment": ["Positive", "Negative", "Neutral"],
                }
            )
            test_data.to_csv(f.name, index=False)
            test_file_path = f.name

        try:
            from tweet_classifier.config import DataConfig
            from tweet_classifier.data.preprocessing import TweetPreprocessor

            data_config = DataConfig(
                text_column="OriginalTweet", label_column="Sentiment"
            )
            preprocessor = TweetPreprocessor()

            df = load_test_data(test_file_path, data_config, preprocessor)

            assert len(df) == 3
            assert "processed_text" in df.columns
            assert "OriginalTweet" in df.columns
            assert "Sentiment" in df.columns

        finally:
            Path(test_file_path).unlink()

    def test_load_test_data_missing_text_column(self):
        """Test error when text column is missing."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            test_data = pd.DataFrame(
                {
                    "WrongColumn": ["text1", "text2"],
                    "Sentiment": ["Positive", "Negative"],
                }
            )
            test_data.to_csv(f.name, index=False)
            test_file_path = f.name

        try:
            from tweet_classifier.config import DataConfig
            from tweet_classifier.data.preprocessing import TweetPreprocessor

            data_config = DataConfig(
                text_column="OriginalTweet", label_column="Sentiment"
            )
            preprocessor = TweetPreprocessor()

            with pytest.raises(
                ValueError, match="Text column 'OriginalTweet' not found"
            ):
                load_test_data(test_file_path, data_config, preprocessor)

        finally:
            Path(test_file_path).unlink()

    def test_load_test_data_file_not_found(self):
        """Test error when test data file doesn't exist."""
        from tweet_classifier.config import DataConfig
        from tweet_classifier.data.preprocessing import TweetPreprocessor

        data_config = DataConfig()
        preprocessor = TweetPreprocessor()

        with pytest.raises(FileNotFoundError, match="Test data file not found"):
            load_test_data("/nonexistent/file.csv", data_config, preprocessor)


class TestDatasetCreation:
    """Test dataset creation from DataFrame."""

    def test_create_test_dataset_with_labels(self):
        """Test creating dataset with labels."""
        # Mock tokenizer
        mock_tokenizer = MagicMock()

        # Create test DataFrame
        df = pd.DataFrame(
            {"processed_text": ["text1", "text2", "text3"], "Sentiment": [0, 1, 2]}
        )

        from tweet_classifier.config import DataConfig

        data_config = DataConfig(label_column="Sentiment")

        dataset = create_test_dataset(df, mock_tokenizer, data_config)

        assert len(dataset) == 3
        assert dataset.labels == [0, 1, 2]
        assert dataset.texts == ["text1", "text2", "text3"]

    def test_create_test_dataset_without_labels(self):
        """Test creating dataset without labels."""
        # Mock tokenizer
        mock_tokenizer = MagicMock()

        # Create test DataFrame without label column
        df = pd.DataFrame({"processed_text": ["text1", "text2", "text3"]})

        from tweet_classifier.config import DataConfig

        data_config = DataConfig(label_column="Sentiment")

        dataset = create_test_dataset(df, mock_tokenizer, data_config)

        assert len(dataset) == 3
        assert dataset.labels is None
        assert dataset.texts == ["text1", "text2", "text3"]

    def test_create_test_dataset_string_labels(self):
        """Test creating dataset with string labels."""
        # Mock tokenizer
        mock_tokenizer = MagicMock()

        # Create test DataFrame with string labels
        df = pd.DataFrame(
            {
                "processed_text": ["text1", "text2", "text3"],
                "Sentiment": ["Positive", "Negative", "Neutral"],
            }
        )

        from tweet_classifier.config import DataConfig

        data_config = DataConfig(label_column="Sentiment")

        dataset = create_test_dataset(df, mock_tokenizer, data_config)

        assert len(dataset) == 3
        assert dataset.labels == [3, 1, 2]  # Mapped to integer IDs
        assert dataset.texts == ["text1", "text2", "text3"]


class TestMetricsComputation:
    """Test metrics computation functionality."""

    def test_compute_evaluation_metrics(self):
        """Test comprehensive metrics computation."""
        # Create sample predictions and labels
        predictions = np.array(
            [
                [0.1, 0.7, 0.1, 0.05, 0.05],  # Predicted: Negative (1)
                [0.05, 0.05, 0.8, 0.05, 0.05],  # Predicted: Neutral (2)
                [0.05, 0.05, 0.05, 0.8, 0.05],  # Predicted: Positive (3)
                [0.05, 0.05, 0.05, 0.05, 0.8],  # Predicted: Extremely Positive (4)
            ]
        )
        labels = np.array([1, 2, 3, 4])  # All correct predictions

        metrics = compute_evaluation_metrics(predictions, labels)

        # Check structure
        assert "overall_metrics" in metrics
        assert "per_class_metrics" in metrics
        assert "classification_report" in metrics
        assert "class_distribution" in metrics
        assert "prediction_stats" in metrics

        # Check overall metrics
        overall = metrics["overall_metrics"]
        assert overall["accuracy"] == 1.0  # Perfect predictions

        # Check prediction stats
        pred_stats = metrics["prediction_stats"]
        assert pred_stats["total_samples"] == 4
        assert abs(pred_stats["mean_confidence"] - 0.775) < 0.01  # Approximately 0.775


class TestResultSaving:
    """Test result saving functionality."""

    def test_save_evaluation_results_with_labels(self):
        """Test saving results when labels are available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            # Create sample data
            predictions = np.array(
                [
                    [0.1, 0.8, 0.05, 0.025, 0.025],
                    [0.05, 0.05, 0.8, 0.05, 0.05],
                ]
            )
            labels = np.array([1, 2])
            test_df = pd.DataFrame(
                {
                    "OriginalTweet": ["text1", "text2"],
                    "processed_text": ["text1", "text2"],
                }
            )

            # Create sample metrics
            metrics = {
                "overall_metrics": {
                    "accuracy": 1.0,
                    "f1_weighted": 1.0,
                    "f1_macro": 1.0,
                },
                "prediction_stats": {
                    "total_samples": 2,
                    "mean_confidence": 0.8,
                    "std_confidence": 0.0,
                },
            }

            save_evaluation_results(
                metrics, predictions, labels, test_df, output_dir, save_predictions=True
            )

            # Check that files were created
            assert (output_dir / "metrics.json").exists()
            assert (output_dir / "evaluation_report.txt").exists()
            assert (output_dir / "predictions.csv").exists()

            # Check metrics file content
            with open(output_dir / "metrics.json") as f:
                saved_metrics = json.load(f)
                assert saved_metrics["overall_metrics"]["accuracy"] == 1.0

            # Check predictions file
            pred_df = pd.read_csv(output_dir / "predictions.csv")
            assert len(pred_df) == 2
            assert "predicted_class" in pred_df.columns
            assert "confidence" in pred_df.columns
            assert "correct" in pred_df.columns

    def test_save_evaluation_results_without_labels(self):
        """Test saving results when labels are not available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            # Create sample data
            predictions = np.array(
                [
                    [0.1, 0.8, 0.05, 0.025, 0.025],
                    [0.05, 0.05, 0.8, 0.05, 0.05],
                ]
            )
            labels = None
            test_df = pd.DataFrame(
                {
                    "OriginalTweet": ["text1", "text2"],
                    "processed_text": ["text1", "text2"],
                }
            )

            # Create sample metrics
            metrics = {
                "prediction_stats": {
                    "total_samples": 2,
                    "mean_confidence": 0.8,
                    "std_confidence": 0.0,
                }
            }

            save_evaluation_results(
                metrics, predictions, labels, test_df, output_dir, save_predictions=True
            )

            # Check that files were created
            assert (output_dir / "metrics.json").exists()
            assert (output_dir / "evaluation_report.txt").exists()
            assert (output_dir / "predictions.csv").exists()

            # Check predictions file doesn't have correctness column
            pred_df = pd.read_csv(output_dir / "predictions.csv")
            assert "correct" not in pred_df.columns
            assert "predicted_class" in pred_df.columns
            assert "confidence" in pred_df.columns


class TestErrorHandling:
    """Test error handling scenarios."""

    def test_invalid_json_config(self):
        """Test handling of invalid JSON config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir)
            config_file = model_path / "training_config.json"

            # Write invalid JSON
            with open(config_file, "w") as f:
                f.write("invalid json content")

            with pytest.raises(json.JSONDecodeError):
                load_training_config(model_path)

    def test_empty_dataframe_handling(self):
        """Test handling of empty DataFrame."""
        from tweet_classifier.config import DataConfig
        from tweet_classifier.data.preprocessing import TweetPreprocessor

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            # Create empty CSV with headers
            pd.DataFrame(columns=["OriginalTweet", "Sentiment"]).to_csv(
                f.name, index=False
            )
            test_file_path = f.name

        try:
            data_config = DataConfig()
            preprocessor = TweetPreprocessor()

            df = load_test_data(test_file_path, data_config, preprocessor)
            assert len(df) == 0
            # Note: Empty DataFrame returns early from preprocessing so processed_text may not be added
            assert set(df.columns) >= {"OriginalTweet", "Sentiment"}

        finally:
            Path(test_file_path).unlink()
