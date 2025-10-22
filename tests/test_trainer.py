"""
Unit tests for the TweetTrainer class.

This module tests the training pipeline orchestration including configuration
validation, WandB integration, dataset loading, and model training.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from tweet_classifier.config import DataConfig, ModelConfig, TrainingConfig
from tweet_classifier.training.trainer import TweetTrainer, create_trainer_from_configs


class TestTweetTrainer:
    """Test cases for TweetTrainer class."""

    @pytest.fixture
    def sample_configs(self):
        """Create sample configuration objects for testing."""
        data_config = DataConfig(
            raw_data_path="data/raw/test.csv",
            splits_dir="data/test_splits",
            train_split=0.7,
            val_split=0.2,
            test_split=0.1,
            random_seed=42,
            max_length=64,
            batch_size=8,
        )

        model_config = ModelConfig(
            model_name="distilbert-base-uncased",
            num_labels=5,
            max_length=64,
            cache_dir="models/test_cache",
        )

        training_config = TrainingConfig(
            num_epochs=1,
            learning_rate=2e-5,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            wandb_project="test-project",
            report_to=[],  # Disable WandB for testing
        )

        return data_config, model_config, training_config

    def test_trainer_initialization(self, sample_configs):
        """Test TweetTrainer initialization with valid configurations."""
        data_config, model_config, training_config = sample_configs

        trainer = TweetTrainer(data_config, model_config, training_config)

        assert trainer.data_config == data_config
        assert trainer.model_config == model_config
        assert trainer.training_config == training_config
        assert not trainer.wandb_initialized

    def test_trainer_initialization_invalid_num_labels(self, sample_configs):
        """Test TweetTrainer initialization with invalid num_labels."""
        data_config, model_config, training_config = sample_configs
        model_config.num_labels = 3  # Invalid for 5-class classification

        with pytest.raises(ValueError, match="Model configured for 3 labels"):
            TweetTrainer(data_config, model_config, training_config)

    def test_trainer_initialization_invalid_learning_rate(self, sample_configs):
        """Test TweetTrainer initialization with invalid learning rate."""
        data_config, model_config, training_config = sample_configs
        training_config.learning_rate = -0.01  # Invalid negative learning rate

        with pytest.raises(ValueError, match="Learning rate must be positive"):
            TweetTrainer(data_config, model_config, training_config)

    def test_trainer_max_length_consistency(self, sample_configs):
        """Test that max_length is synchronized between configs."""
        data_config, model_config, training_config = sample_configs
        model_config.max_length = 128  # Different from data_config

        trainer = TweetTrainer(data_config, model_config, training_config)

        # Should be synchronized to data_config value
        assert trainer.model_config.max_length == trainer.data_config.max_length

    @patch("tweet_classifier.training.trainer.wandb")
    def test_setup_experiment_with_wandb(self, mock_wandb, sample_configs):
        """Test WandB experiment setup."""
        data_config, model_config, training_config = sample_configs
        training_config.report_to = ["wandb"]

        trainer = TweetTrainer(data_config, model_config, training_config)
        trainer.setup_experiment()

        mock_wandb.init.assert_called_once()
        assert trainer.wandb_initialized

    def test_setup_experiment_without_wandb(self, sample_configs):
        """Test experiment setup when WandB is disabled."""
        data_config, model_config, training_config = sample_configs
        # report_to is already empty in sample_configs

        trainer = TweetTrainer(data_config, model_config, training_config)
        trainer.setup_experiment()

        assert not trainer.wandb_initialized

    @patch("tweet_classifier.training.trainer.TweetClassifier")
    def test_initialize_model_and_tokenizer(self, mock_classifier, sample_configs):
        """Test model and tokenizer initialization."""
        data_config, model_config, training_config = sample_configs

        # Mock the classifier
        mock_model = Mock()
        mock_model.config.num_labels = 5
        mock_model.to.return_value = mock_model
        mock_model.parameters.return_value = [torch.tensor([1.0, 2.0])]

        mock_tokenizer = Mock()

        mock_classifier_instance = Mock()
        mock_classifier_instance.model = mock_model
        mock_classifier_instance.tokenizer = mock_tokenizer
        mock_classifier.return_value = mock_classifier_instance

        trainer = TweetTrainer(data_config, model_config, training_config)
        model, tokenizer = trainer.initialize_model_and_tokenizer()

        assert model == mock_model
        assert tokenizer == mock_tokenizer
        mock_model.to.assert_called_once_with(trainer.device)

    def test_get_training_arguments(self, sample_configs):
        """Test TrainingArguments creation."""
        data_config, model_config, training_config = sample_configs

        trainer = TweetTrainer(data_config, model_config, training_config)
        training_args = trainer.get_training_arguments()

        assert training_args.num_train_epochs == training_config.num_epochs
        assert training_args.learning_rate == training_config.learning_rate
        assert (
            training_args.per_device_train_batch_size
            == training_config.per_device_train_batch_size
        )
        assert training_args.eval_strategy == "epoch"
        assert (
            training_args.load_best_model_at_end
            == training_config.load_best_model_at_end
        )

    @patch("tweet_classifier.training.trainer.create_datasets_from_splits")
    def test_load_datasets(self, mock_create_datasets, sample_configs):
        """Test dataset loading."""
        data_config, model_config, training_config = sample_configs

        # Mock datasets
        mock_train_dataset = MagicMock()
        mock_train_dataset.__len__.return_value = 100
        mock_val_dataset = MagicMock()
        mock_val_dataset.__len__.return_value = 30

        mock_create_datasets.return_value = {
            "train": mock_train_dataset,
            "val": mock_val_dataset,
        }

        trainer = TweetTrainer(data_config, model_config, training_config)
        tokenizer = Mock()

        with tempfile.TemporaryDirectory() as temp_dir:
            datasets = trainer.load_datasets(temp_dir, tokenizer)

            assert "train" in datasets
            assert "val" in datasets
            mock_create_datasets.assert_called_once()

    def test_load_datasets_missing_directory(self, sample_configs):
        """Test dataset loading with missing directory."""
        data_config, model_config, training_config = sample_configs

        trainer = TweetTrainer(data_config, model_config, training_config)
        tokenizer = Mock()

        with pytest.raises(FileNotFoundError, match="Splits directory not found"):
            trainer.load_datasets("/nonexistent/path", tokenizer)

    def test_create_trainer_from_configs(self, sample_configs):
        """Test factory function for creating trainer."""
        data_config, model_config, training_config = sample_configs

        trainer = create_trainer_from_configs(
            data_config, model_config, training_config
        )

        assert isinstance(trainer, TweetTrainer)
        assert trainer.data_config == data_config
        assert trainer.model_config == model_config
        assert trainer.training_config == training_config

    @patch("json.dump")
    @patch("tweet_classifier.training.trainer.wandb")
    def test_save_model_artifacts(self, mock_wandb, mock_json_dump, sample_configs):
        """Test saving model artifacts."""
        data_config, model_config, training_config = sample_configs

        trainer = TweetTrainer(data_config, model_config, training_config)
        trainer.wandb_initialized = False  # Disable WandB artifact logging

        # Mock trainer object
        mock_trainer = Mock()
        mock_trainer.save_model = Mock()

        with tempfile.TemporaryDirectory() as temp_dir:
            trainer.save_model_artifacts(mock_trainer, temp_dir)

            mock_trainer.save_model.assert_called_once()
            mock_json_dump.assert_called_once()

            # Check that config file was created
            config_path = Path(temp_dir) / "training_config.json"
            assert config_path.exists()

    @patch("tweet_classifier.training.trainer.torch.cuda.is_available")
    def test_device_selection_cuda(self, mock_cuda_available, sample_configs):
        """Test device selection when CUDA is available."""
        mock_cuda_available.return_value = True
        data_config, model_config, training_config = sample_configs

        trainer = TweetTrainer(data_config, model_config, training_config)

        assert str(trainer.device) == "cuda"

    @patch("tweet_classifier.training.trainer.torch.cuda.is_available")
    def test_device_selection_cpu(self, mock_cuda_available, sample_configs):
        """Test device selection when CUDA is not available."""
        mock_cuda_available.return_value = False
        data_config, model_config, training_config = sample_configs

        trainer = TweetTrainer(data_config, model_config, training_config)

        assert str(trainer.device) == "cpu"


class TestIntegration:
    """Integration tests for the complete training pipeline."""

    @pytest.fixture
    def mock_training_environment(self):
        """Set up a complete mock training environment."""
        with (
            patch(
                "tweet_classifier.training.trainer.TweetClassifier"
            ) as mock_classifier,
            patch(
                "tweet_classifier.training.trainer.create_datasets_from_splits"
            ) as mock_datasets,
            patch("tweet_classifier.training.trainer.Trainer") as mock_trainer_class,
            patch("tweet_classifier.training.trainer.wandb"),
        ):
            # Mock model and tokenizer
            mock_model = Mock()
            mock_model.config.num_labels = 5
            mock_model.to.return_value = mock_model
            mock_model.parameters.return_value = [torch.tensor([1.0])]

            mock_tokenizer = Mock()

            mock_classifier_instance = Mock()
            mock_classifier_instance.model = mock_model
            mock_classifier_instance.tokenizer = mock_tokenizer
            mock_classifier.return_value = mock_classifier_instance

            # Mock datasets
            mock_train_dataset = MagicMock()
            mock_train_dataset.__len__.return_value = 100
            mock_val_dataset = MagicMock()
            mock_val_dataset.__len__.return_value = 30
            mock_test_dataset = MagicMock()
            mock_test_dataset.__len__.return_value = 20

            mock_datasets.return_value = {
                "train": mock_train_dataset,
                "val": mock_val_dataset,
                "test": mock_test_dataset,
            }

            # Mock trainer
            mock_trainer_instance = Mock()
            mock_trainer_instance.train.return_value = {"train_loss": 0.5}
            mock_trainer_instance.evaluate.return_value = {"eval_f1": 0.85}
            mock_trainer_instance.state.best_model_checkpoint = "checkpoint-100"
            mock_trainer_instance.state.log_history = [{"eval_f1": 0.85}]
            mock_trainer_instance.save_model = Mock()
            mock_trainer_class.return_value = mock_trainer_instance

            yield {
                "classifier": mock_classifier,
                "datasets": mock_datasets,
                "trainer_class": mock_trainer_class,
                "trainer_instance": mock_trainer_instance,
            }

    def test_complete_training_pipeline(self, mock_training_environment):
        """Test the complete training pipeline end-to-end."""
        # Create configurations
        data_config = DataConfig(
            splits_dir="data/test_splits",
            max_length=64,
            batch_size=8,
        )

        model_config = ModelConfig(
            model_name="distilbert-base-uncased",
            num_labels=5,
            max_length=64,
        )

        training_config = TrainingConfig(
            num_epochs=1,
            learning_rate=2e-5,
            report_to=[],  # Disable WandB
        )

        trainer = TweetTrainer(data_config, model_config, training_config)

        with tempfile.TemporaryDirectory() as temp_dir:
            results = trainer.train(temp_dir)

            # Verify results structure
            assert "train_results" in results
            assert "test_metrics" in results
            assert "best_model_checkpoint" in results
            assert "final_metrics" in results

            # Verify trainer was called
            mock_trainer = mock_training_environment["trainer_instance"]
            mock_trainer.train.assert_called_once()
            mock_trainer.evaluate.assert_called_once()
            mock_trainer.save_model.assert_called_once()
