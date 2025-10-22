"""
Metrics module for 5-class tweet sentiment classification evaluation.

This module provides comprehensive metrics calculation for evaluating model
performance on the 5-class sentiment classification task. It includes functions
for computing accuracy, F1 scores, precision, recall, and other metrics with
support for weighted and macro averaging to handle class imbalance.

The module is designed to integrate seamlessly with HuggingFace Trainer and
provides detailed per-class metrics for identifying model strengths and weaknesses
across different sentiment categories.

Example:
    Basic usage with HuggingFace Trainer:
        >>> from tweet_classifier.models.metrics import compute_metrics
        >>> from transformers import Trainer
        >>>
        >>> trainer = Trainer(
        ...     model=model,
        ...     compute_metrics=compute_metrics,
        ...     ...
        ... )
        >>> trainer.train()

    Standalone usage:
        >>> from tweet_classifier.models.metrics import compute_metrics
        >>> from transformers import EvalPrediction
        >>> import numpy as np
        >>>
        >>> # Create sample predictions and labels
        >>> predictions = np.random.randn(100, 5)  # Logits for 5 classes
        >>> labels = np.random.randint(0, 5, 100)  # True labels
        >>>
        >>> # Compute metrics
        >>> eval_pred = EvalPrediction(predictions=predictions, label_ids=labels)
        >>> metrics = compute_metrics(eval_pred)
        >>> print(f"Weighted F1: {metrics['f1_weighted']:.3f}")

    Getting detailed classification report:
        >>> from tweet_classifier.models.metrics import get_classification_report
        >>> y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
        >>> y_pred = [0, 1, 2, 3, 4, 1, 1, 2, 3, 3]
        >>> report = get_classification_report(y_true, y_pred)
        >>> print(report)
"""

import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from transformers import EvalPrediction

from tweet_classifier.constants import SENTIMENT_LABELS, SENTIMENT_LABELS_SHORT

logger = logging.getLogger(__name__)


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    """
    Compute metrics for 5-class sentiment classification.

    This function is designed to be used with HuggingFace Trainer's
    compute_metrics parameter. It calculates a comprehensive set of
    metrics including accuracy, F1 scores, precision, recall, and MCC.

    Args:
        eval_pred: HuggingFace EvalPrediction containing:
            - predictions: Logits or probabilities of shape (n_samples, 5)
            - label_ids: True labels of shape (n_samples,)

    Returns:
        Dictionary mapping metric names to their values. Includes:
            - accuracy: Overall classification accuracy
            - f1_weighted: Weighted F1 score (primary metric)
            - f1_macro: Macro-averaged F1 score
            - precision_weighted: Weighted precision
            - precision_macro: Macro-averaged precision
            - recall_weighted: Weighted recall
            - recall_macro: Macro-averaged recall
            - mcc: Matthews Correlation Coefficient
            - f1_class_X_name: Per-class F1 scores for each sentiment
            - precision_class_X_name: Per-class precision scores
            - recall_class_X_name: Per-class recall scores

    Raises:
        ValueError: If predictions or labels have invalid shapes or values

    Example:
        >>> eval_pred = EvalPrediction(
        ...     predictions=np.array([[2.1, 0.5, -1.2, 0.3, 0.8],
        ...                           [-0.5, 1.2, 0.3, 2.5, 0.1]]),
        ...     label_ids=np.array([0, 3])
        ... )
        >>> metrics = compute_metrics(eval_pred)
        >>> print(f"Accuracy: {metrics['accuracy']:.2f}")
    """
    # Extract predictions and labels
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids

    # Validate inputs
    if predictions is None or labels is None:
        raise ValueError("Predictions and labels cannot be None")

    if len(predictions) != len(labels):
        raise ValueError(
            f"Predictions and labels must have same length. "
            f"Got {len(predictions)} predictions and {len(labels)} labels"
        )

    # Convert logits to class predictions
    if len(predictions.shape) == 2:
        # Predictions are logits or probabilities
        pred_classes = np.argmax(predictions, axis=1)
    else:
        # Predictions are already class indices
        pred_classes = predictions

    # Validate label range
    if labels.min() < 0 or labels.max() > 4:
        raise ValueError(
            f"Labels must be in range [0, 4] for 5-class classification. "
            f"Got min={labels.min()}, max={labels.max()}"
        )

    # Ensure pred_classes are also in valid range
    pred_classes = np.clip(pred_classes, 0, 4)

    # Initialize metrics dictionary
    metrics = {}

    # Calculate overall accuracy
    metrics["accuracy"] = accuracy_score(labels, pred_classes)

    # Calculate F1 scores
    # Weighted F1 (primary metric) - weighted by support of each class
    metrics["f1_weighted"] = f1_score(
        labels, pred_classes, average="weighted", labels=list(range(5)), zero_division=0
    )

    # Macro F1 - simple average across all classes
    metrics["f1_macro"] = f1_score(
        labels, pred_classes, average="macro", labels=list(range(5)), zero_division=0
    )

    # Per-class F1 scores
    f1_per_class = f1_score(
        labels, pred_classes, average=None, labels=list(range(5)), zero_division=0
    )
    for i in range(5):
        label_name = SENTIMENT_LABELS[i].lower().replace(" ", "_")
        metrics[f"f1_class_{i}_{label_name}"] = float(f1_per_class[i])

    # Calculate Precision scores
    metrics["precision_weighted"] = precision_score(
        labels, pred_classes, average="weighted", labels=list(range(5)), zero_division=0
    )

    metrics["precision_macro"] = precision_score(
        labels, pred_classes, average="macro", labels=list(range(5)), zero_division=0
    )

    # Per-class precision
    precision_per_class = precision_score(
        labels, pred_classes, average=None, labels=list(range(5)), zero_division=0
    )
    for i in range(5):
        label_name = SENTIMENT_LABELS[i].lower().replace(" ", "_")
        metrics[f"precision_class_{i}_{label_name}"] = float(precision_per_class[i])

    # Calculate Recall scores
    metrics["recall_weighted"] = recall_score(
        labels, pred_classes, average="weighted", labels=list(range(5)), zero_division=0
    )

    metrics["recall_macro"] = recall_score(
        labels, pred_classes, average="macro", labels=list(range(5)), zero_division=0
    )

    # Per-class recall
    recall_per_class = recall_score(
        labels, pred_classes, average=None, labels=list(range(5)), zero_division=0
    )
    for i in range(5):
        label_name = SENTIMENT_LABELS[i].lower().replace(" ", "_")
        metrics[f"recall_class_{i}_{label_name}"] = float(recall_per_class[i])

    # Calculate Matthews Correlation Coefficient
    try:
        metrics["mcc"] = matthews_corrcoef(labels, pred_classes)
    except Exception as e:
        logger.warning(f"Failed to calculate MCC: {e}")
        metrics["mcc"] = 0.0

    # Log summary of key metrics
    logger.info(
        f"Metrics computed - Accuracy: {metrics['accuracy']:.3f}, "
        f"F1 Weighted: {metrics['f1_weighted']:.3f}, "
        f"F1 Macro: {metrics['f1_macro']:.3f}"
    )

    return metrics


def get_classification_report(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    output_dict: bool = False,
) -> Any:
    """
    Generate detailed classification report for 5-class sentiment.

    Creates a comprehensive report showing precision, recall, f1-score,
    and support for each sentiment class, along with averaged metrics.

    Args:
        y_true: True labels (0-4)
        y_pred: Predicted labels (0-4)
        output_dict: If True, return dictionary instead of string

    Returns:
        Formatted classification report string or dictionary

    Example:
        >>> y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
        >>> y_pred = [0, 1, 2, 3, 4, 1, 1, 2, 3, 3]
        >>> report = get_classification_report(y_true, y_pred)
        >>> print(report)
    """
    # Ensure numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Create target names list
    target_names = [SENTIMENT_LABELS[i] for i in range(5)]

    # Generate classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(5)),
        target_names=target_names,
        output_dict=output_dict,
        zero_division=0,
    )

    if not output_dict:
        # Add header to string report
        header = "\n" + "=" * 60 + "\n"
        header += "5-Class Sentiment Classification Report\n"
        header += "=" * 60 + "\n"
        if isinstance(report, str):
            report = header + report
        else:
            # Fallback in case of unexpected type
            report = header + str(report)

    return report


def calculate_per_class_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
) -> dict[str, dict[str, Any]]:
    """
    Calculate detailed metrics for each sentiment class.

    Computes precision, recall, f1-score, and support for each of the
    5 sentiment classes, returning them in a structured dictionary format.

    Args:
        y_true: True labels (0-4)
        y_pred: Predicted labels (0-4)

    Returns:
        Nested dictionary with structure:
            {
                "class_name": {
                    "precision": float,
                    "recall": float,
                    "f1": float,
                    "support": int
                },
                ...
            }

    Example:
        >>> y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
        >>> y_pred = [0, 1, 2, 3, 4, 1, 1, 2, 3, 3]
        >>> metrics = calculate_per_class_metrics(y_true, y_pred)
        >>> print(metrics["Neutral"]["f1"])
    """
    # Ensure numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Get classification report as dictionary
    report_dict = get_classification_report(y_true, y_pred, output_dict=True)

    # Type guard - ensure we have a dictionary
    if not isinstance(report_dict, dict):
        raise ValueError(
            "Classification report must return dictionary when output_dict=True"
        )

    # Extract per-class metrics
    per_class_metrics: dict[str, dict[str, Any]] = {}

    for i in range(5):
        class_name = SENTIMENT_LABELS[i]
        if class_name in report_dict:
            class_data = report_dict[class_name]
            if isinstance(class_data, dict):
                per_class_metrics[class_name] = {
                    "precision": class_data.get("precision", 0.0),
                    "recall": class_data.get("recall", 0.0),
                    "f1": class_data.get("f1-score", 0.0),
                    "support": int(class_data.get("support", 0)),
                }
            else:
                # Handle unexpected format
                per_class_metrics[class_name] = {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "support": int(np.sum(y_true == i)),
                }
        else:
            # Handle missing class in predictions
            per_class_metrics[class_name] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": int(np.sum(y_true == i)),
            }

    # Add overall metrics
    per_class_metrics["overall"] = {
        "accuracy": report_dict.get("accuracy", 0.0),
        "macro_avg": report_dict.get("macro avg", {}),
        "weighted_avg": report_dict.get("weighted avg", {}),
    }

    return per_class_metrics


def plot_confusion_matrix(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    labels: list[str] | None = None,
    normalize: bool = False,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "Blues",
    title: str | None = None,
) -> plt.Figure:
    """
    Create confusion matrix visualization for 5-class sentiment.

    Generates a heatmap visualization of the confusion matrix with
    sentiment labels and optional normalization.

    Args:
        y_true: True labels (0-4)
        y_pred: Predicted labels (0-4)
        labels: Custom labels for axes (defaults to sentiment names)
        normalize: If True, normalize by true label counts
        figsize: Figure size as (width, height)
        cmap: Colormap for heatmap
        title: Custom title for the plot

    Returns:
        Matplotlib figure object

    Example:
        >>> y_true = np.random.randint(0, 5, 100)
        >>> y_pred = np.random.randint(0, 5, 100)
        >>> fig = plot_confusion_matrix(y_true, y_pred)
        >>> plt.show()
    """
    # Ensure numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Use default labels if not provided
    if labels is None:
        labels = [SENTIMENT_LABELS_SHORT[i] for i in range(5)]

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))

    # Normalize if requested
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        fmt = ".2f"
    else:
        fmt = "d"

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Count" if not normalize else "Proportion"},
        ax=ax,
    )

    # Set labels and title
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)

    if title is None:
        title = "Confusion Matrix - 5-Class Sentiment Classification"
        if normalize:
            title += " (Normalized)"
    ax.set_title(title, fontsize=14, pad=20)

    # Rotate x-axis labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Adjust layout
    plt.tight_layout()

    return fig


def compute_class_distribution(
    labels: list[int] | np.ndarray,
) -> dict[str, int | float]:
    """
    Compute distribution of sentiment classes in dataset.

    Args:
        labels: Array of labels (0-4)

    Returns:
        Dictionary with class counts and percentages

    Example:
        >>> labels = [0, 0, 1, 2, 2, 2, 3, 4]
        >>> dist = compute_class_distribution(labels)
        >>> print(f"Neutral: {dist['Neutral_percent']:.1f}%")
    """
    labels = np.array(labels)
    total = len(labels)

    distribution: dict[str, int | float] = {"total": total}

    for i in range(5):
        class_name = SENTIMENT_LABELS[i]
        count = np.sum(labels == i)
        distribution[f"{class_name}_count"] = int(count)
        distribution[f"{class_name}_percent"] = (
            float(count / total * 100) if total > 0 else 0.0
        )

    return distribution
