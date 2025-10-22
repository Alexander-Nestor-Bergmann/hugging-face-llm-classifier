"""
Unit tests for the training script.

This module tests the core functions of the training script to ensure
proper configuration loading, argument parsing, and pipeline setup.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

from scripts.train import (
    create_config_objects,
    create_parser,
    load_config,
    merge_config_with_args,
    setup_data_pipeline,
    validate_config,
)


class TestArgumentParser:
    """Test argument parser functionality."""

    def test_create_parser(self):
        """Test parser creation with all arguments."""
        parser = create_parser()

        # Test with minimal required arguments
        args = parser.parse_args(["--config", "test_config.yaml"])
        assert args.config == "test_config.yaml"
        assert args.debug is False
        assert args.dry_run is False

    def test_parser_with_all_options(self):
        """Test parser with all options."""
        parser = create_parser()
        args = parser.parse_args(
            [
                "--config",
                "test_config.yaml",
                "--output-dir",
                "custom/output",
                "--wandb-project",
                "test-project",
                "--debug",
                "--log-level",
                "DEBUG",
                "--dry-run",
                "--seed",
                "123",
            ]
        )

        assert args.config == "test_config.yaml"
        assert args.output_dir == "custom/output"
        assert args.wandb_project == "test-project"
        assert args.debug is True
        assert args.log_level == "DEBUG"
        assert args.dry_run is True
        assert args.seed == 123


class TestConfigurationLoading:
    """Test configuration loading and merging."""

    def test_load_config_basic(self):
        """Test basic YAML config loading."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(
                {
                    "data": {"raw_data_path": "data/test.csv"},
                    "model": {"model_name": "distilbert-base-uncased"},
                    "training": {"num_epochs": 3},
                },
                f,
            )
            config_path = f.name

        try:
            args = Mock()
            args.output_dir = None
            args.wandb_project = None
            args.seed = None
            args.resume_from = None

            config = load_config(config_path, args)

            assert "data" in config
            assert "model" in config
            assert "training" in config
            # Path should be resolved to absolute path
            assert config["data"]["raw_data_path"].endswith("data/test.csv")
            assert config["model"]["model_name"] == "distilbert-base-uncased"
            assert config["training"]["num_epochs"] == 3

        finally:
            Path(config_path).unlink()

    def test_load_config_file_not_found(self):
        """Test config loading with non-existent file."""
        args = Mock()

        with pytest.raises(FileNotFoundError):
            load_config("nonexistent.yaml", args)

    def test_merge_config_with_args(self):
        """Test CLI argument merging."""
        config = {
            "data": {"raw_data_path": "data/test.csv"},
            "training": {"num_epochs": 3},
        }

        args = Mock()
        args.output_dir = "custom/output"
        args.wandb_project = "test-project"
        args.seed = 123
        args.resume_from = "checkpoint-100"

        merged_config = merge_config_with_args(config, args, Path("/tmp"))

        assert merged_config["training"]["output_dir"] == "custom/output"
        assert merged_config["training"]["wandb_project"] == "test-project"
        assert merged_config["data"]["random_seed"] == 123
        assert merged_config["training"]["random_seed"] == 123
        assert merged_config["training"]["resume_from_checkpoint"] == "checkpoint-100"


class TestConfigValidation:
    """Test configuration validation."""

    @patch("scripts.train.Path")
    def test_validate_config_valid(self, mock_path):
        """Test validation with valid config."""
        # Mock Path.exists() to return True
        mock_path.return_value.exists.return_value = True

        config = {
            "data": {"raw_data_path": "data/test.csv"},
            "model": {"model_name": "distilbert-base-uncased"},
            "training": {"num_epochs": 3},
        }

        # Should not raise any exceptions
        validate_config(config)

    def test_validate_config_missing_sections(self):
        """Test validation with missing required sections."""
        config = {
            "data": {"raw_data_path": "data/test.csv"},
            # Missing 'model' and 'training' sections
        }

        with pytest.raises(ValueError, match="Missing required configuration section"):
            validate_config(config)


class TestConfigObjects:
    """Test configuration object creation."""

    def test_create_config_objects(self):
        """Test creating dataclass objects from config."""
        config = {
            "data": {"raw_data_path": "data/test.csv", "batch_size": 32},
            "model": {"model_name": "distilbert-base-uncased", "num_labels": 5},
            "training": {"num_epochs": 3, "learning_rate": 2e-5},
        }

        data_config, model_config, training_config = create_config_objects(config)

        assert data_config.raw_data_path == "data/test.csv"
        assert data_config.batch_size == 32
        assert model_config.model_name == "distilbert-base-uncased"
        assert model_config.num_labels == 5
        assert training_config.num_epochs == 3
        assert training_config.learning_rate == 2e-5


class TestDataPipeline:
    """Test data pipeline setup."""

    def test_setup_data_pipeline(self):
        """Test data preprocessing pipeline setup."""
        from tweet_classifier.config import DataConfig

        data_config = DataConfig()
        preprocessor = setup_data_pipeline(data_config)

        # Should return a TweetPreprocessor instance
        assert preprocessor is not None
        assert hasattr(preprocessor, "clean_text")


class TestArtifactSaving:
    """Test artifact saving functionality."""

    def test_save_artifacts(self):
        """Test saving training artifacts."""
        from scripts.train import save_artifacts

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            metrics = {
                "train_loss": 0.5,
                "eval_f1_weighted": 0.85,
                "final_metrics": {"accuracy": 0.9},
            }

            config = {
                "data": {"raw_data_path": "data/test.csv"},
                "model": {"model_name": "distilbert-base-uncased"},
                "training": {"num_epochs": 3},
            }

            save_artifacts(metrics, config, output_dir)

            # Check that files were created
            assert (output_dir / "metrics.json").exists()
            assert (output_dir / "config.yaml").exists()

            # Check file contents
            with open(output_dir / "metrics.json") as f:
                saved_metrics = json.load(f)
                assert saved_metrics["train_loss"] == 0.5
                assert saved_metrics["eval_f1_weighted"] == 0.85

            with open(output_dir / "config.yaml") as f:
                saved_config = yaml.safe_load(f)
                assert saved_config["data"]["raw_data_path"] == "data/test.csv"
