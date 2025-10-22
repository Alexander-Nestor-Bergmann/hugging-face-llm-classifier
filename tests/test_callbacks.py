"""
Unit tests for custom training callbacks.

This module tests the callback implementations for WandB logging,
example predictions, and model checkpointing.
"""

import tempfile
from unittest.mock import Mock, patch

import numpy as np
import pytest
from transformers import TrainerControl, TrainerState, TrainingArguments

from tweet_classifier.config import TrainingConfig
from tweet_classifier.training.callbacks import (
    ExamplePredictionsCallback,
    ModelCheckpointCallback,
    WandBMetricsCallback,
    create_callbacks,
)


class TestWandBMetricsCallback:
    """Test cases for WandBMetricsCallback."""

    @pytest.fixture
    def callback(self):
        """Create a WandBMetricsCallback instance."""
        return WandBMetricsCallback(
            log_confusion_matrix=True,
            log_per_class_metrics=True,
            log_frequency=100,
        )

    @pytest.fixture
    def mock_state(self):
        """Create a mock TrainerState."""
        state = Mock(spec=TrainerState)
        state.epoch = 1.0
        state.global_step = 100
        return state

    @pytest.fixture
    def mock_args(self):
        """Create mock TrainingArguments."""
        args = Mock(spec=TrainingArguments)
        return args

    @pytest.fixture
    def mock_control(self):
        """Create mock TrainerControl."""
        return Mock(spec=TrainerControl)

    def test_initialization(self, callback):
        """Test callback initialization."""
        assert callback.log_confusion_matrix is True
        assert callback.log_per_class_metrics is True
        assert callback.log_frequency == 100
        assert callback.predictions == []
        assert callback.labels == []

    @patch("tweet_classifier.training.callbacks.sns")
    @patch("tweet_classifier.training.callbacks.plt")
    def test_create_confusion_matrix(self, mock_plt, mock_sns, callback):
        """Test confusion matrix creation."""
        y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
        y_pred = [0, 1, 2, 3, 4, 1, 0, 3, 2, 4]

        # Create figure mock
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        fig = callback._create_confusion_matrix(y_true, y_pred)

        assert fig == mock_fig
        mock_plt.subplots.assert_called_once()
        mock_plt.tight_layout.assert_called_once()
        mock_sns.heatmap.assert_called_once()

    @patch("tweet_classifier.training.callbacks.wandb")
    def test_log_per_class_metrics(self, mock_wandb, callback):
        """Test per-class metrics logging."""
        mock_wandb.run = Mock()  # Simulate WandB initialized
        mock_wandb.Table = Mock(return_value=Mock())
        mock_wandb.log = Mock()

        y_true = [0, 1, 2, 3, 4] * 10
        y_pred = [0, 1, 2, 3, 4] * 10  # Perfect predictions

        callback._log_per_class_metrics(y_true, y_pred, epoch=1)

        # Check that WandB table was created and logged
        mock_wandb.Table.assert_called_once()
        assert mock_wandb.log.call_count > 0

    @patch("tweet_classifier.training.callbacks.wandb")
    def test_on_evaluate_without_wandb(
        self, mock_wandb, callback, mock_args, mock_state, mock_control
    ):
        """Test on_evaluate when WandB is not initialized."""
        mock_wandb.run = None

        metrics = {"eval_loss": 0.5, "eval_f1": 0.85}
        callback.on_evaluate(mock_args, mock_state, mock_control, metrics)

        # Should not log anything
        mock_wandb.log.assert_not_called()

    @patch("tweet_classifier.training.callbacks.sns")
    @patch("tweet_classifier.training.callbacks.wandb")
    @patch("tweet_classifier.training.callbacks.plt")
    def test_on_evaluate_with_predictions(
        self,
        mock_plt,
        mock_wandb,
        mock_sns,
        callback,
        mock_args,
        mock_state,
        mock_control,
    ):
        """Test on_evaluate with accumulated predictions."""
        mock_wandb.run = Mock()
        mock_wandb.Image = Mock()
        mock_wandb.log = Mock()
        mock_wandb.Table = Mock(return_value=Mock())

        # Mock plt to avoid figure issues
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_plt.close = Mock()

        # Add some predictions
        callback.predictions = [0, 1, 2, 3, 4]
        callback.labels = [0, 1, 2, 3, 4]

        metrics = {"eval_loss": 0.5}
        callback.on_evaluate(mock_args, mock_state, mock_control, metrics)

        # Should create confusion matrix and log metrics
        assert mock_wandb.log.call_count > 0
        # Predictions should be cleared
        assert callback.predictions == []
        assert callback.labels == []

    def test_on_prediction_step(self, callback, mock_args, mock_state, mock_control):
        """Test prediction accumulation."""
        # Create mock predictions and labels
        predictions = np.array(
            [[0.1, 0.8, 0.05, 0.03, 0.02], [0.7, 0.1, 0.1, 0.05, 0.05]]
        )
        label_ids = np.array([1, 0])

        callback.on_prediction_step(
            mock_args,
            mock_state,
            mock_control,
            predictions=predictions,
            label_ids=label_ids,
        )

        # Check accumulated predictions
        assert callback.predictions == [1, 0]  # argmax of predictions
        assert callback.labels == [1, 0]


class TestExamplePredictionsCallback:
    """Test cases for ExamplePredictionsCallback."""

    @pytest.fixture
    def callback(self):
        """Create an ExamplePredictionsCallback instance."""
        return ExamplePredictionsCallback(
            num_examples_per_class=3,
            log_frequency=50,
        )

    def test_initialization(self, callback):
        """Test callback initialization."""
        assert callback.num_examples_per_class == 3
        assert callback.log_frequency == 50
        assert callback.example_texts == []
        assert callback.example_predictions == []
        assert callback.example_labels == []
        assert callback.example_scores == []

    def test_sample_predictions(self, callback):
        """Test stratified sampling of predictions."""
        texts = [f"text_{i}" for i in range(20)]
        predictions = [i % 5 for i in range(20)]  # 4 examples per class
        labels = [i % 5 for i in range(20)]
        scores = [0.9] * 20

        sampled = callback._sample_predictions(texts, predictions, labels, scores)
        sampled_texts, sampled_preds, sampled_labels, sampled_scores = sampled

        # Should have at most 3 examples per class (15 total)
        assert len(sampled_texts) <= 15
        # Check that we have examples from multiple classes
        unique_labels = set(sampled_labels)
        assert len(unique_labels) >= 4  # Should have most classes represented

    @patch("tweet_classifier.training.callbacks.wandb")
    def test_create_predictions_table(self, mock_wandb, callback):
        """Test WandB table creation for predictions."""
        mock_wandb.Table = Mock(return_value=Mock())

        texts = ["positive tweet", "negative tweet", "neutral tweet"]
        predictions = [3, 1, 2]
        labels = [3, 0, 2]
        scores = [0.95, 0.87, 0.92]

        table = callback._create_predictions_table(
            texts, predictions, labels, scores, epoch=1
        )

        mock_wandb.Table.assert_called_once()
        assert table is not None


class TestModelCheckpointCallback:
    """Test cases for ModelCheckpointCallback."""

    @pytest.fixture
    def callback(self):
        """Create a ModelCheckpointCallback instance."""
        with tempfile.TemporaryDirectory() as tmpdir:
            callback = ModelCheckpointCallback(
                save_dir=tmpdir,
                metric_name="eval_f1_weighted",
                save_best_only=True,
            )
            yield callback

    def test_initialization(self, callback):
        """Test callback initialization."""
        assert callback.metric_name == "eval_f1_weighted"
        assert callback.save_best_only is True
        assert callback.best_score is None
        assert callback.patience_counter == 0
        assert callback.save_dir.exists()

    @patch("tweet_classifier.training.callbacks.wandb")
    def test_on_evaluate_improvement(self, mock_wandb, callback):
        """Test checkpoint saving on metric improvement."""
        mock_wandb.run = None  # No WandB for this test

        # Mock model and tokenizer
        mock_model = Mock()
        mock_model.save_pretrained = Mock()
        mock_tokenizer = Mock()
        mock_tokenizer.save_pretrained = Mock()

        # First evaluation
        state = Mock(global_step=100)
        metrics = {"eval_f1_weighted": 0.80}

        callback.on_evaluate(
            Mock(), state, Mock(), metrics, model=mock_model, tokenizer=mock_tokenizer
        )

        assert callback.best_score == 0.80
        assert callback.patience_counter == 0
        mock_model.save_pretrained.assert_called_once()

        # Second evaluation with improvement
        state.global_step = 200
        metrics = {"eval_f1_weighted": 0.85}

        callback.on_evaluate(
            Mock(), state, Mock(), metrics, model=mock_model, tokenizer=mock_tokenizer
        )

        assert callback.best_score == 0.85
        assert callback.patience_counter == 0

    def test_on_evaluate_no_improvement(self, callback):
        """Test patience counter when no improvement."""
        callback.best_score = 0.85

        state = Mock(global_step=100)
        metrics = {"eval_f1_weighted": 0.83}

        callback.on_evaluate(Mock(), state, Mock(), metrics)

        assert callback.best_score == 0.85  # No change
        assert callback.patience_counter == 1


class TestCreateCallbacks:
    """Test the callback factory function."""

    def test_create_callbacks_with_wandb(self):
        """Test callback creation with WandB enabled."""
        config = TrainingConfig(
            report_to=["wandb"],
            wandb_project="test-project",
            logging_steps=50,
            eval_steps=100,
        )

        callbacks = create_callbacks(config)

        # Should create WandB-related callbacks
        assert len(callbacks) >= 2
        assert any(isinstance(cb, WandBMetricsCallback) for cb in callbacks)

    def test_create_callbacks_without_wandb(self):
        """Test callback creation without WandB."""
        config = TrainingConfig(
            report_to=[],  # No WandB
            metric_for_best_model="eval_f1_weighted",
        )

        callbacks = create_callbacks(config)

        # Should still create checkpoint callback
        assert len(callbacks) >= 1
        assert any(isinstance(cb, ModelCheckpointCallback) for cb in callbacks)

    def test_create_callbacks_with_custom_config(self):
        """Test callback creation with custom configuration."""
        config = TrainingConfig(
            report_to=["wandb"],
            wandb_project="test-project",
        )
        # Add custom attributes
        config.log_predictions = True
        config.num_prediction_examples = 10
        config.save_best_model = True
        config.checkpoint_dir = "custom/checkpoints"

        callbacks = create_callbacks(config)

        # Should create all configured callbacks
        assert len(callbacks) == 3
        assert any(isinstance(cb, WandBMetricsCallback) for cb in callbacks)
        assert any(isinstance(cb, ExamplePredictionsCallback) for cb in callbacks)
        assert any(isinstance(cb, ModelCheckpointCallback) for cb in callbacks)
