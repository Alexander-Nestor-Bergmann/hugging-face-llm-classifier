"""
Custom training callbacks for enhanced monitoring and logging.

This module provides custom callbacks that extend HuggingFace Trainer's callback
system to provide rich visualizations and metrics tracking specifically tailored
for 5-class tweet sentiment classification. The callbacks integrate with WandB
for experiment tracking and provide detailed insights into model performance.

The module includes:
- WandBMetricsCallback: Logs confusion matrices, per-class metrics, and training
  progress
- ExamplePredictionsCallback: Samples and logs prediction examples during evaluation
- ModelCheckpointCallback: Custom checkpoint saving based on weighted F1 score

Example:
    Basic usage with TweetTrainer:
        >>> from tweet_classifier.training.callbacks import create_callbacks
        >>> from tweet_classifier.config import TrainingConfig
        >>>
        >>> config = TrainingConfig(wandb_project="tweet-sentiment")
        >>> callbacks = create_callbacks(config)
        >>> trainer = Trainer(
        ...     model=model,
        ...     callbacks=callbacks,
        ...     # ... other args
        ... )

    Individual callback usage:
        >>> from tweet_classifier.training.callbacks import WandBMetricsCallback
        >>>
        >>> wandb_callback = WandBMetricsCallback(
        ...     log_confusion_matrix=True,
        ...     log_per_class_metrics=True,
        ... )
        >>> trainer.add_callback(wandb_callback)
"""

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

import wandb
from tweet_classifier.config import TrainingConfig
from tweet_classifier.constants import NUM_SENTIMENT_CLASSES, SENTIMENT_LABELS

logger = logging.getLogger(__name__)


class WandBMetricsCallback(TrainerCallback):
    """
    Callback for logging detailed metrics and visualizations to WandB.

    This callback logs confusion matrices, per-class metrics, training curves,
    and other visualizations to WandB during model evaluation. It's designed
    specifically for 5-class sentiment classification tasks.

    Attributes:
        log_confusion_matrix: Whether to log confusion matrix visualizations
        log_per_class_metrics: Whether to log per-class precision/recall/F1
        log_frequency: How often to log metrics (in steps)
        predictions: Accumulated predictions for confusion matrix
        labels: Accumulated true labels for confusion matrix
    """

    def __init__(
        self,
        log_confusion_matrix: bool = True,
        log_per_class_metrics: bool = True,
        log_frequency: int = 100,
    ):
        """
        Initialize the WandBMetricsCallback.

        Args:
            log_confusion_matrix: Whether to generate and log confusion matrices
            log_per_class_metrics: Whether to log per-class metrics
            log_frequency: Frequency of logging in steps
        """
        self.log_confusion_matrix = log_confusion_matrix
        self.log_per_class_metrics = log_per_class_metrics
        self.log_frequency = log_frequency

        # Accumulated predictions and labels for confusion matrix
        self.predictions: list[int] = []
        self.labels: list[int] = []

        logger.info("WandBMetricsCallback initialized")

    def _create_confusion_matrix(
        self, y_true: list[int], y_pred: list[int]
    ) -> plt.Figure:
        """
        Create a confusion matrix visualization for 5-class sentiment.

        Args:
            y_true: True labels (0-4)
            y_pred: Predicted labels (0-4)

        Returns:
            Matplotlib figure containing the confusion matrix heatmap
        """
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_SENTIMENT_CLASSES)))

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))

        # Create heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[SENTIMENT_LABELS[i] for i in range(NUM_SENTIMENT_CLASSES)],
            yticklabels=[SENTIMENT_LABELS[i] for i in range(NUM_SENTIMENT_CLASSES)],
            ax=ax,
            cbar_kws={"label": "Count"},
        )

        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title("Confusion Matrix - 5-Class Sentiment Classification", fontsize=14)

        # Rotate x-axis labels for better readability
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        plt.tight_layout()
        return fig

    def _log_per_class_metrics(
        self, y_true: list[int], y_pred: list[int], epoch: int | None = None
    ) -> None:
        """
        Calculate and log per-class metrics to WandB.

        Args:
            y_true: True labels (0-4)
            y_pred: Predicted labels (0-4)
            epoch: Current epoch number (optional)
        """
        # Calculate per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(NUM_SENTIMENT_CLASSES)), average=None
        )

        # Create metrics table
        metrics_data = []
        for i in range(NUM_SENTIMENT_CLASSES):
            metrics_data.append(
                [
                    SENTIMENT_LABELS[i],
                    float(precision[i]),
                    float(recall[i]),
                    float(f1[i]),
                    int(support[i]),
                ]
            )

        # Create WandB table
        columns = ["Class", "Precision", "Recall", "F1-Score", "Support"]
        table = wandb.Table(columns=columns, data=metrics_data)

        # Log to WandB
        log_dict = {"per_class_metrics": table}
        if epoch is not None:
            log_dict["epoch"] = epoch

        wandb.log(log_dict)

        # Also log individual metrics for easier plotting
        for i in range(NUM_SENTIMENT_CLASSES):
            label_name = SENTIMENT_LABELS[i]
            metric_prefix = f"class_{label_name.lower().replace(' ', '_')}"
            wandb.log(
                {
                    f"{metric_prefix}/precision": float(precision[i]),
                    f"{metric_prefix}/recall": float(recall[i]),
                    f"{metric_prefix}/f1": float(f1[i]),
                }
            )

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """
        Called after model evaluation.

        Args:
            args: Training arguments
            state: Current trainer state
            control: Trainer control flow
            metrics: Evaluation metrics
            **kwargs: Additional arguments including model and eval_dataloader
        """
        # Check if WandB is initialized
        if wandb.run is None:
            logger.debug("WandB not initialized, skipping metrics logging")
            return

        # Log basic metrics
        current_epoch = state.epoch if state.epoch is not None else 0
        logger.info(f"Evaluation completed at epoch {current_epoch}")

        # If we have accumulated predictions, create visualizations
        if self.predictions and self.labels:
            try:
                # Create and log confusion matrix
                if self.log_confusion_matrix:
                    fig = self._create_confusion_matrix(self.labels, self.predictions)
                    wandb.log(
                        {
                            "confusion_matrix": wandb.Image(fig),
                            "epoch": current_epoch,
                        }
                    )
                    plt.close(fig)  # Important: close figure to free memory

                # Log per-class metrics
                if self.log_per_class_metrics:
                    self._log_per_class_metrics(
                        self.labels, self.predictions, epoch=current_epoch
                    )

                # Clear accumulated predictions
                self.predictions = []
                self.labels = []

            except Exception as e:
                logger.error(f"Error logging metrics to WandB: {e}")

    def on_prediction_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """
        Called during prediction step to accumulate predictions.

        Args:
            args: Training arguments
            state: Current trainer state
            control: Trainer control flow
            **kwargs: Contains predictions and label_ids
        """
        # Extract predictions and labels from kwargs
        predictions = kwargs.get("predictions")
        label_ids = kwargs.get("label_ids")

        if predictions is not None and label_ids is not None:
            # Convert to numpy arrays if they're tensors
            if isinstance(predictions, torch.Tensor):
                predictions = predictions.cpu().numpy()
            if isinstance(label_ids, torch.Tensor):
                label_ids = label_ids.cpu().numpy()

            # Get predicted classes (argmax for classification)
            if len(predictions.shape) > 1:
                pred_classes = np.argmax(predictions, axis=1)
            else:
                pred_classes = predictions

            # Accumulate for confusion matrix
            self.predictions.extend(pred_classes.tolist())
            self.labels.extend(label_ids.tolist())


class ExamplePredictionsCallback(TrainerCallback):
    """
    Callback for logging example predictions during evaluation.

    This callback samples predictions from each class and logs them to WandB
    as a table, showing the original text, true label, predicted label, and
    confidence scores for analysis.

    Attributes:
        num_examples_per_class: Number of examples to sample from each class
        log_frequency: How often to log examples (in steps)
        example_texts: Accumulated example texts
        example_predictions: Accumulated predictions for examples
        example_labels: Accumulated true labels for examples
        example_scores: Accumulated confidence scores
    """

    def __init__(
        self,
        num_examples_per_class: int = 5,
        log_frequency: int = 100,
    ):
        """
        Initialize the ExamplePredictionsCallback.

        Args:
            num_examples_per_class: Number of examples to sample per sentiment class
            log_frequency: Frequency of logging in steps
        """
        self.num_examples_per_class = num_examples_per_class
        self.log_frequency = log_frequency

        # Accumulated examples
        self.example_texts: list[str] = []
        self.example_predictions: list[int] = []
        self.example_labels: list[int] = []
        self.example_scores: list[float] = []

        logger.info("ExamplePredictionsCallback initialized")

    def _sample_predictions(
        self,
        texts: list[str],
        predictions: list[int],
        labels: list[int],
        scores: list[float],
    ) -> tuple[list[str], list[int], list[int], list[float]]:
        """
        Sample predictions stratified by class.

        Args:
            texts: All texts
            predictions: All predictions
            labels: All true labels
            scores: All confidence scores

        Returns:
            Tuple of sampled (texts, predictions, labels, scores)
        """
        sampled_texts = []
        sampled_predictions = []
        sampled_labels = []
        sampled_scores = []

        # Sample from each class
        for class_id in range(NUM_SENTIMENT_CLASSES):
            # Find indices for this class
            class_indices = [i for i, label in enumerate(labels) if label == class_id]

            # Sample up to num_examples_per_class
            if class_indices:
                sample_size = min(self.num_examples_per_class, len(class_indices))
                sampled_indices = np.random.choice(
                    class_indices, size=sample_size, replace=False
                )

                for idx in sampled_indices:
                    sampled_texts.append(texts[idx])
                    sampled_predictions.append(predictions[idx])
                    sampled_labels.append(labels[idx])
                    sampled_scores.append(scores[idx])

        return sampled_texts, sampled_predictions, sampled_labels, sampled_scores

    def _create_predictions_table(
        self,
        texts: list[str],
        predictions: list[int],
        labels: list[int],
        scores: list[float],
        epoch: int | None = None,
    ) -> wandb.Table:
        """
        Create a WandB table with prediction examples.

        Args:
            texts: Example texts
            predictions: Predicted labels
            labels: True labels
            scores: Confidence scores
            epoch: Current epoch

        Returns:
            WandB table with prediction examples
        """
        # Create table data
        data = []
        for text, pred, label, score in zip(
            texts, predictions, labels, scores, strict=False
        ):
            data.append(
                [
                    epoch if epoch is not None else 0,
                    text[:200],  # Truncate long texts
                    SENTIMENT_LABELS[label],
                    SENTIMENT_LABELS[pred],
                    float(score),
                    "✓" if pred == label else "✗",
                ]
            )

        # Create table
        columns = [
            "Epoch",
            "Text",
            "True Label",
            "Predicted Label",
            "Confidence",
            "Correct",
        ]
        table = wandb.Table(columns=columns, data=data)

        return table

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """
        Called after evaluation to log example predictions.

        Args:
            args: Training arguments
            state: Current trainer state
            control: Trainer control flow
            metrics: Evaluation metrics
            **kwargs: Additional arguments
        """
        # Check if WandB is initialized
        if wandb.run is None:
            logger.debug("WandB not initialized, skipping example predictions")
            return

        # Check if we should log
        if state.global_step % self.log_frequency != 0:
            return

        # If we have accumulated examples, create and log table
        if self.example_texts:
            try:
                current_epoch = state.epoch if state.epoch is not None else 0

                # Sample predictions if we have too many
                max_examples = self.num_examples_per_class * NUM_SENTIMENT_CLASSES
                if len(self.example_texts) > max_examples:
                    (
                        sampled_texts,
                        sampled_preds,
                        sampled_labels,
                        sampled_scores,
                    ) = self._sample_predictions(
                        self.example_texts,
                        self.example_predictions,
                        self.example_labels,
                        self.example_scores,
                    )
                else:
                    sampled_texts = self.example_texts
                    sampled_preds = self.example_predictions
                    sampled_labels = self.example_labels
                    sampled_scores = self.example_scores

                # Create and log table
                table = self._create_predictions_table(
                    sampled_texts,
                    sampled_preds,
                    sampled_labels,
                    sampled_scores,
                    epoch=current_epoch,
                )

                wandb.log({"prediction_examples": table, "epoch": current_epoch})

                # Clear accumulated examples
                self.example_texts = []
                self.example_predictions = []
                self.example_labels = []
                self.example_scores = []

                logger.info(f"Logged {len(sampled_texts)} prediction examples to WandB")

            except Exception as e:
                logger.error(f"Error logging prediction examples: {e}")


class ModelCheckpointCallback(TrainerCallback):
    """
    Custom callback for model checkpointing based on weighted F1 score.

    This callback saves model checkpoints based on improvements in the weighted
    F1 score, which is particularly important for imbalanced 5-class classification.

    Attributes:
        save_dir: Directory to save checkpoints
        metric_name: Name of the metric to monitor
        save_best_only: Whether to save only the best model
        best_score: Best score seen so far
        patience_counter: Counter for early stopping patience
    """

    def __init__(
        self,
        save_dir: str | Path = "models/checkpoints",
        metric_name: str = "eval_f1_weighted",
        save_best_only: bool = True,
    ):
        """
        Initialize the ModelCheckpointCallback.

        Args:
            save_dir: Directory to save model checkpoints
            metric_name: Name of the metric to monitor for best model
            save_best_only: Whether to save only the best model
        """
        self.save_dir = Path(save_dir)
        self.metric_name = metric_name
        self.save_best_only = save_best_only

        self.best_score: float | None = None
        self.patience_counter = 0

        # Create save directory
        self.save_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"ModelCheckpointCallback initialized with save_dir: {self.save_dir}"
        )

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """
        Check if model should be saved based on metric improvement.

        Args:
            args: Training arguments
            state: Current trainer state
            control: Trainer control flow
            metrics: Evaluation metrics
            **kwargs: Additional arguments including model
        """
        # Get current metric value
        current_score = metrics.get(self.metric_name)

        if current_score is None:
            logger.warning(f"Metric {self.metric_name} not found in evaluation results")
            return

        # Check if this is the best score
        is_best = False
        if self.best_score is None or current_score > self.best_score:
            self.best_score = current_score
            is_best = True
            self.patience_counter = 0
            logger.info(f"New best {self.metric_name}: {current_score:.4f}")
        else:
            self.patience_counter += 1

        # Save checkpoint if needed
        if is_best or not self.save_best_only:
            try:
                model = kwargs.get("model")
                if model is not None:
                    # Create checkpoint name
                    checkpoint_name = f"checkpoint-{state.global_step}"
                    if is_best:
                        checkpoint_name = f"best-{checkpoint_name}"

                    checkpoint_path = self.save_dir / checkpoint_name

                    # Save model
                    model.save_pretrained(checkpoint_path)

                    # Save tokenizer if available
                    tokenizer = kwargs.get("tokenizer")
                    if tokenizer is not None:
                        tokenizer.save_pretrained(checkpoint_path)

                    logger.info(f"Saved checkpoint to {checkpoint_path}")

                    # Log to WandB if available
                    if wandb.run is not None:
                        wandb.log(
                            {
                                "best_score": self.best_score,
                                "checkpoint_saved": checkpoint_name,
                            }
                        )

            except Exception as e:
                logger.error(f"Error saving checkpoint: {e}")


def create_callbacks(config: TrainingConfig) -> list[TrainerCallback]:
    """
    Factory function to create callbacks based on configuration.

    This function creates and configures callbacks based on the training
    configuration, allowing for easy customization of which callbacks are
    active during training.

    Args:
        config: Training configuration object

    Returns:
        List of configured callbacks

    Example:
        >>> config = TrainingConfig(
        ...     wandb_project="tweet-sentiment",
        ...     log_predictions=True,
        ... )
        >>> callbacks = create_callbacks(config)
        >>> trainer = Trainer(callbacks=callbacks, ...)
    """
    callbacks = []

    # Add WandB metrics callback if WandB is enabled
    if "wandb" in config.report_to:
        wandb_callback = WandBMetricsCallback(
            log_confusion_matrix=True,
            log_per_class_metrics=True,
            log_frequency=config.logging_steps,
        )
        callbacks.append(wandb_callback)
        logger.info("Added WandBMetricsCallback")

        # Add example predictions callback if configured
        if getattr(config, "log_predictions", True):
            predictions_callback = ExamplePredictionsCallback(
                num_examples_per_class=getattr(config, "num_prediction_examples", 5),
                log_frequency=config.eval_steps if config.eval_steps else 500,
            )
            callbacks.append(predictions_callback)
            logger.info("Added ExamplePredictionsCallback")

    # Add model checkpoint callback
    if getattr(config, "save_best_model", True):
        checkpoint_callback = ModelCheckpointCallback(
            save_dir=getattr(config, "checkpoint_dir", "models/checkpoints"),
            metric_name=config.metric_for_best_model,
            save_best_only=True,
        )
        callbacks.append(checkpoint_callback)
        logger.info("Added ModelCheckpointCallback")

    logger.info(f"Created {len(callbacks)} callbacks from configuration")
    return callbacks
