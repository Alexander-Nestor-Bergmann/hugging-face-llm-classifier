"""
Model evaluation script for tweet sentiment classifier.

This script provides comprehensive evaluation of trained tweet sentiment
classification models, computing detailed metrics and generating evaluation
reports for the 5-class sentiment classification task.

Usage:
    python scripts/evaluate.py --model-path ./models/best_model
    python scripts/evaluate.py --model-path ./models/best_model \\
        --test-data data/splits/test.csv
    python scripts/evaluate.py --model-path ./models/best_model \\
        --output-dir ./eval_results --save-predictions
    python scripts/evaluate.py --model-path ./models/best_model \\
        --generate-plots --batch-size 32
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from tweet_classifier.config import DataConfig, ModelConfig, TrainingConfig
from tweet_classifier.constants import NUM_SENTIMENT_CLASSES, SENTIMENT_LABELS
from tweet_classifier.data.dataset import TweetDataset
from tweet_classifier.data.preprocessing import TweetPreprocessor
from tweet_classifier.models.metrics import (
    calculate_per_class_metrics,
    compute_class_distribution,
    compute_metrics,
    get_classification_report,
    plot_confusion_matrix,
)

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    level = getattr(logging, log_level.upper())

    # Configure logging format
    format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(
        level=level,
        format=format_str,
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )

    # Reduce verbosity of some loggers unless debug
    if log_level.upper() != "DEBUG":
        logging.getLogger("transformers").setLevel(logging.WARNING)
        logging.getLogger("torch").setLevel(logging.WARNING)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser with all CLI options.

    Returns:
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description="Evaluate tweet sentiment classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--model-path",
        required=True,
        type=str,
        help="Path to saved model directory containing model artifacts",
    )

    # Optional arguments
    parser.add_argument(
        "--test-data",
        type=str,
        default=None,
        help="Path to test CSV file (defaults to data/splits/test.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for evaluation results",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for inference (auto-detected if not specified)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda", "auto"],
        help="Device for inference (auto-detected if not specified)",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save detailed predictions with confidence scores",
    )
    parser.add_argument(
        "--generate-plots",
        action="store_true",
        help="Generate visualization plots (confusion matrix, etc.)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    return parser


def resolve_model_path(model_path: str) -> Path:
    """Resolve and validate model path.

    Args:
        model_path: Path to model directory

    Returns:
        Resolved Path object

    Raises:
        FileNotFoundError: If model path doesn't exist
    """
    path_obj = Path(model_path)
    if not path_obj.is_absolute():
        path_obj = Path.cwd() / path_obj

    path_obj = path_obj.resolve()

    if not path_obj.exists():
        raise FileNotFoundError(f"Model path not found: {path_obj}")

    if not path_obj.is_dir():
        raise FileNotFoundError(f"Model path must be a directory: {path_obj}")

    return path_obj


def load_training_config(model_path: Path) -> dict[str, Any]:
    """Load training configuration from saved artifacts.

    Args:
        model_path: Path to model directory

    Returns:
        Dictionary containing training configuration

    Raises:
        FileNotFoundError: If training config file not found
        json.JSONDecodeError: If config file is invalid JSON
    """
    config_file = model_path / "training_config.json"

    if not config_file.exists():
        raise FileNotFoundError(
            f"Training configuration not found: {config_file}. "
            f"Make sure the model was saved with training artifacts."
        )

    logger.info(f"Loading training configuration from {config_file}")

    with open(config_file) as f:
        config_data: dict[str, Any] = json.load(f)

    return config_data


def create_config_objects(
    config_data: dict[str, Any],
) -> tuple[DataConfig, ModelConfig, TrainingConfig]:
    """Create configuration objects from saved training config.

    Args:
        config_data: Dictionary containing training configuration

    Returns:
        Tuple of (DataConfig, ModelConfig, TrainingConfig) instances
    """
    data_config = DataConfig(**config_data.get("data_config", {}))
    model_config = ModelConfig(**config_data.get("model_config", {}))
    training_config = TrainingConfig(**config_data.get("training_config", {}))

    return data_config, model_config, training_config


def load_model_and_tokenizer(
    model_path: Path, model_config: ModelConfig, device: torch.device
) -> tuple[Any, Any]:
    """Load trained model and tokenizer from saved artifacts.

    Args:
        model_path: Path to model directory
        model_config: Model configuration
        device: Device for model execution

    Returns:
        Tuple of (model, tokenizer)

    Raises:
        Exception: If model loading fails
    """
    logger.info(f"Loading model from {model_path}")

    try:
        # Load the saved model state
        # First try to load from the model_path directly (if it's a HF model dir)
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
            tokenizer = AutoTokenizer.from_pretrained(str(model_path))

            # Move model to device
            model = model.to(device)
            model.eval()

            logger.info(f"Model loaded successfully on device: {device}")

            # Validate model configuration
            if hasattr(model, "config") and hasattr(model.config, "num_labels"):
                if model.config.num_labels != NUM_SENTIMENT_CLASSES:
                    logger.warning(
                        f"Model num_labels ({model.config.num_labels}) differs from "
                        f"expected ({NUM_SENTIMENT_CLASSES})"
                    )

            return model, tokenizer

        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            raise

    except Exception as e:
        logger.error(f"Failed to initialize model and tokenizer: {e}")
        raise


def get_optimal_batch_size(
    device: torch.device, user_batch_size: int | None = None
) -> int:
    """Determine optimal batch size based on device and memory.

    Args:
        device: Target device for inference
        user_batch_size: User-specified batch size (overrides auto-detection)

    Returns:
        Optimal batch size for the device
    """
    if user_batch_size is not None:
        logger.info(f"Using user-specified batch size: {user_batch_size}")
        return user_batch_size

    if device.type == "cuda":
        # Try to determine available GPU memory
        try:
            props = torch.cuda.get_device_properties(device)
            gpu_memory_gb = props.total_memory / (1024**3)
            if gpu_memory_gb >= 8:
                batch_size = 64
            elif gpu_memory_gb >= 4:
                batch_size = 32
            else:
                batch_size = 16
        except Exception:
            # Fallback if GPU memory detection fails
            batch_size = 32
    else:
        # Conservative batch size for CPU
        batch_size = 16

    logger.info(f"Auto-detected batch size: {batch_size} for device: {device}")
    return batch_size


def load_test_data(
    test_data_path: str | None, data_config: DataConfig, preprocessor: TweetPreprocessor
) -> pd.DataFrame:
    """Load and validate test data.

    Args:
        test_data_path: Path to test CSV file (None for default)
        data_config: Data configuration
        preprocessor: Tweet preprocessor

    Returns:
        Loaded and validated test DataFrame

    Raises:
        FileNotFoundError: If test data file not found
        ValueError: If test data format is invalid
    """
    # Determine test data path
    if test_data_path is None:
        test_data_path = "data/splits/test.csv"

    test_path = Path(test_data_path)
    if not test_path.is_absolute():
        test_path = Path.cwd() / test_path

    if not test_path.exists():
        raise FileNotFoundError(f"Test data file not found: {test_path}")

    logger.info(f"Loading test data from {test_path}")

    # Load CSV
    try:
        df = pd.read_csv(test_path)
        logger.info(f"Loaded {len(df)} test samples")
    except Exception as e:
        raise ValueError(f"Failed to load test data: {e}") from e

    # Validate required columns
    if data_config.text_column not in df.columns:
        raise ValueError(
            f"Text column '{data_config.text_column}' not found in test data. "
            f"Available columns: {list(df.columns)}"
        )

    # Check if labels are available
    has_labels = data_config.label_column in df.columns
    if not has_labels:
        logger.warning(
            f"Label column '{data_config.label_column}' not found. "
            f"Running inference-only evaluation."
        )
    else:
        logger.info("Labels found in test data. Will compute evaluation metrics.")

    # Preprocess text data
    logger.info("Preprocessing test data...")
    df = preprocessor.process_dataframe(df, data_config.text_column, "processed_text")

    return df


def create_test_dataset(
    df: pd.DataFrame, tokenizer: Any, data_config: DataConfig
) -> TweetDataset:
    """Create TweetDataset from test DataFrame.

    Args:
        df: Test DataFrame with preprocessed text
        tokenizer: Model tokenizer
        data_config: Data configuration

    Returns:
        TweetDataset instance for inference
    """
    # Extract texts
    texts = df["processed_text"].tolist()

    # Extract labels if available
    labels = None
    if data_config.label_column in df.columns:
        # Map string labels to integers if needed
        if df[data_config.label_column].dtype == "object":
            from tweet_classifier.constants import LABEL_TO_ID

            labels = df[data_config.label_column].map(LABEL_TO_ID).tolist()
        else:
            labels = df[data_config.label_column].tolist()

    # Create dataset
    dataset = TweetDataset(
        texts=texts,
        labels=labels,
        tokenizer=tokenizer,
        max_length=data_config.max_length,
    )

    logger.info(f"Created dataset with {len(dataset)} samples")
    return dataset


def run_inference(
    model: Any, dataset: TweetDataset, batch_size: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run batch inference on test dataset.

    Args:
        model: Trained model
        dataset: Test dataset
        batch_size: Batch size for inference
        device: Device for computation

    Returns:
        Tuple of (predictions, labels) where labels is None if not available
    """
    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Avoid multiprocessing issues
        pin_memory=True if device.type == "cuda" else False,
    )

    model.eval()
    all_predictions = []
    all_labels = []
    has_labels = dataset.labels is not None

    logger.info(f"Running inference on {len(dataset)} samples...")

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Get model predictions
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            # Convert to probabilities and store
            probabilities = torch.softmax(logits, dim=-1)
            all_predictions.append(probabilities.cpu().numpy())

            # Store labels if available
            if has_labels and "labels" in batch:
                all_labels.append(batch["labels"].numpy())

    # Concatenate all predictions
    predictions = np.vstack(all_predictions)

    # Concatenate labels if available
    labels = np.concatenate(all_labels) if has_labels and all_labels else None

    logger.info(f"Inference completed. Predictions shape: {predictions.shape}")

    return predictions, labels


def compute_evaluation_metrics(
    predictions: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    """Compute comprehensive evaluation metrics.

    Args:
        predictions: Model predictions (probabilities)
        labels: True labels

    Returns:
        Dictionary containing all evaluation metrics
    """
    logger.info("Computing evaluation metrics...")

    # Convert predictions to class indices
    pred_classes = np.argmax(predictions, axis=1)

    # Use existing metrics function (adapted for direct usage)
    from transformers import EvalPrediction

    eval_pred = EvalPrediction(predictions=predictions, label_ids=labels)
    metrics = compute_metrics(eval_pred)

    # Add additional metrics
    per_class_metrics = calculate_per_class_metrics(labels, pred_classes)
    classification_report = get_classification_report(
        labels, pred_classes, output_dict=True
    )
    class_distribution = compute_class_distribution(labels)

    # Combine all metrics
    comprehensive_metrics = {
        "overall_metrics": metrics,
        "per_class_metrics": per_class_metrics,
        "classification_report": classification_report,
        "class_distribution": class_distribution,
        "prediction_stats": {
            "total_samples": len(predictions),
            "mean_confidence": float(np.mean(np.max(predictions, axis=1))),
            "std_confidence": float(np.std(np.max(predictions, axis=1))),
        },
    }

    return comprehensive_metrics


def save_evaluation_results(
    metrics: dict[str, Any],
    predictions: np.ndarray,
    labels: np.ndarray | None,
    test_df: pd.DataFrame,
    output_dir: Path,
    save_predictions: bool = False,
) -> None:
    """Save evaluation results to files.

    Args:
        metrics: Computed evaluation metrics
        predictions: Model predictions (probabilities)
        labels: True labels (None if not available)
        test_df: Original test DataFrame
        output_dir: Output directory
        save_predictions: Whether to save detailed predictions
    """
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving evaluation results to {output_dir}")

    # Save metrics as JSON
    metrics_file = output_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info(f"Metrics saved to {metrics_file}")

    # Save human-readable report
    report_file = output_dir / "evaluation_report.txt"
    with open(report_file, "w") as f:
        f.write("Tweet Sentiment Classifier Evaluation Report\n")
        f.write("=" * 50 + "\n\n")

        if labels is not None:
            overall = metrics["overall_metrics"]
            f.write("Overall Performance:\n")
            f.write(f"  Accuracy: {overall['accuracy']:.4f}\n")
            f.write(f"  Weighted F1: {overall['f1_weighted']:.4f}\n")
            f.write(f"  Macro F1: {overall['f1_macro']:.4f}\n\n")

            # Add classification report
            if "classification_report" in metrics:
                report_str = get_classification_report(
                    labels, np.argmax(predictions, axis=1), output_dict=False
                )
                f.write(f"Detailed Classification Report:\n{report_str}\n\n")

        # Add prediction statistics
        pred_stats = metrics["prediction_stats"]
        f.write("Prediction Statistics:\n")
        f.write(f"  Total Samples: {pred_stats['total_samples']}\n")
        f.write(f"  Mean Confidence: {pred_stats['mean_confidence']:.4f}\n")
        f.write(f"  Std Confidence: {pred_stats['std_confidence']:.4f}\n")

    logger.info(f"Report saved to {report_file}")

    # Save detailed predictions if requested
    if save_predictions:
        pred_classes = np.argmax(predictions, axis=1)
        confidence_scores = np.max(predictions, axis=1)

        # Create predictions DataFrame
        pred_df = test_df.copy()
        pred_df["predicted_class"] = pred_classes
        pred_df["predicted_label"] = [SENTIMENT_LABELS[i] for i in pred_classes]
        pred_df["confidence"] = confidence_scores

        # Add probability columns
        for i in range(NUM_SENTIMENT_CLASSES):
            pred_df[f"prob_{SENTIMENT_LABELS[i]}"] = predictions[:, i]

        # Add correctness if labels available
        if labels is not None:
            pred_df["correct"] = pred_classes == labels

        pred_file = output_dir / "predictions.csv"
        pred_df.to_csv(pred_file, index=False)
        logger.info(f"Detailed predictions saved to {pred_file}")


def generate_plots(
    predictions: np.ndarray, labels: np.ndarray, output_dir: Path
) -> None:
    """Generate evaluation visualization plots.

    Args:
        predictions: Model predictions (probabilities)
        labels: True labels
        output_dir: Output directory for plots
    """
    if labels is None:
        logger.warning("Cannot generate plots without true labels")
        return

    logger.info("Generating evaluation plots...")

    pred_classes = np.argmax(predictions, axis=1)

    # Generate confusion matrix
    try:
        fig = plot_confusion_matrix(
            labels,
            pred_classes,
            normalize=False,
            title="Confusion Matrix - Tweet Sentiment Classification",
        )
        confusion_file = output_dir / "confusion_matrix.png"
        fig.savefig(confusion_file, dpi=300, bbox_inches="tight")
        logger.info(f"Confusion matrix saved to {confusion_file}")

        # Also save normalized version
        fig_norm = plot_confusion_matrix(
            labels,
            pred_classes,
            normalize=True,
            title="Normalized Confusion Matrix - Tweet Sentiment Classification",
        )
        confusion_norm_file = output_dir / "confusion_matrix_normalized.png"
        fig_norm.savefig(confusion_norm_file, dpi=300, bbox_inches="tight")
        logger.info(f"Normalized confusion matrix saved to {confusion_norm_file}")

    except Exception as e:
        logger.error(f"Failed to generate confusion matrix: {e}")


def main() -> None:
    """Main entry point for evaluation script."""
    try:
        # Parse arguments
        args = create_parser().parse_args()

        # Setup logging
        setup_logging(args.log_level)
        logger.info("Starting tweet sentiment classifier evaluation")

        # Resolve and validate model path
        model_path = resolve_model_path(args.model_path)

        # Load training configuration
        config_data = load_training_config(model_path)
        data_config, model_config, training_config = create_config_objects(config_data)

        # Determine device
        if args.device == "cpu":
            device = torch.device("cpu")
        elif args.device == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA requested but not available. Using CPU.")
                device = torch.device("cpu")
            else:
                device = torch.device("cuda")
        else:  # auto or None
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Using device: {device}")

        # Load model and tokenizer
        model, tokenizer = load_model_and_tokenizer(model_path, model_config, device)

        # Create preprocessor from saved configuration
        preprocessor = TweetPreprocessor.from_data_config(data_config)

        # Load test data
        test_df = load_test_data(args.test_data, data_config, preprocessor)

        # Create test dataset
        test_dataset = create_test_dataset(test_df, tokenizer, data_config)

        # Determine batch size
        batch_size = get_optimal_batch_size(device, args.batch_size)

        # Run inference
        predictions, labels = run_inference(model, test_dataset, batch_size, device)

        # Setup output directory
        output_dir = Path(args.output_dir)

        # Compute metrics if labels are available
        if labels is not None:
            metrics = compute_evaluation_metrics(predictions, labels)

            # Generate plots if requested
            if args.generate_plots:
                generate_plots(predictions, labels, output_dir)
        else:
            # Create basic metrics for inference-only mode
            pred_classes = np.argmax(predictions, axis=1)
            metrics = {
                "prediction_stats": {
                    "total_samples": len(predictions),
                    "mean_confidence": float(np.mean(np.max(predictions, axis=1))),
                    "std_confidence": float(np.std(np.max(predictions, axis=1))),
                    "predicted_distribution": {
                        SENTIMENT_LABELS[i]: int(np.sum(pred_classes == i))
                        for i in range(NUM_SENTIMENT_CLASSES)
                    },
                }
            }
            logger.info("Running in inference-only mode (no ground truth labels)")

        # Save results
        save_evaluation_results(
            metrics, predictions, labels, test_df, output_dir, args.save_predictions
        )

        # Log summary
        if labels is not None:
            overall = metrics["overall_metrics"]
            logger.info(
                f"Evaluation completed successfully! "
                f"Accuracy: {overall['accuracy']:.4f}, "
                f"Weighted F1: {overall['f1_weighted']:.4f}"
            )
        else:
            pred_stats = metrics["prediction_stats"]
            logger.info(
                f"Inference completed successfully! "
                f"Processed {pred_stats['total_samples']} samples with "
                f"mean confidence: {pred_stats['mean_confidence']:.4f}"
            )

        logger.info(f"Results saved to: {output_dir}")

    except KeyboardInterrupt:
        logger.warning("Evaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        try:
            if args.log_level == "DEBUG":
                import traceback

                traceback.print_exc()
        except NameError:
            # args not defined (parsing failed), show traceback anyway
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
