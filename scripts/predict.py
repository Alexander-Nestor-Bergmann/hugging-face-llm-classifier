"""
Inference script for tweet sentiment classification.

This script provides a command-line interface for making predictions using a
trained tweet sentiment classifier. It supports multiple input methods (direct
text, stdin, file, interactive) and output formats (simple, detailed, JSON, CSV)
for the 5-class sentiment classification task.

Usage:
    python scripts/predict.py --model-path ./models/best_model --text "Great news!"
    echo "Bad news" | python scripts/predict.py --model-path ./models/best_model --stdin
    python scripts/predict.py --model-path ./models/best_model --input-file tweets.txt
    python scripts/predict.py --model-path ./models/best_model --interactive
    python scripts/predict.py --model-path ./models/best_model \\
        --text "Good vaccine!" --output-format json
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from tweet_classifier.constants import SENTIMENT_LABELS
from tweet_classifier.data.preprocessing import TweetPreprocessor

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO", debug: bool = False) -> None:
    """Setup logging configuration.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        debug: Whether to enable debug mode with verbose output
    """
    level = getattr(logging, log_level.upper())
    if debug:
        level = logging.DEBUG

    # Configure logging format
    format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(
        level=level,
        format=format_str,
        handlers=[
            logging.StreamHandler(sys.stderr),  # Use stderr for logs
        ],
    )

    # Reduce verbosity of some loggers unless in debug mode
    if not debug:
        logging.getLogger("transformers").setLevel(logging.WARNING)
        logging.getLogger("torch").setLevel(logging.WARNING)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser with all CLI options.

    Returns:
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description="Predict sentiment for tweets using trained model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model arguments
    parser.add_argument(
        "--model-path",
        required=True,
        type=str,
        help="Path to trained model directory",
    )

    # Input arguments (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--text",
        type=str,
        help="Single tweet text to predict",
    )
    input_group.add_argument(
        "--input-file",
        type=str,
        help="Path to file containing tweets (one per line or CSV)",
    )
    input_group.add_argument(
        "--stdin",
        action="store_true",
        help="Read tweets from standard input",
    )
    input_group.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode for continuous predictions",
    )

    # Output arguments
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["simple", "detailed", "json", "csv"],
        default="simple",
        help="Output format for predictions",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        help="Save predictions to file (optional)",
    )

    # Processing arguments
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda", "auto"],
        default="auto",
        help="Device for model inference",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for processing multiple tweets",
    )

    # Filtering arguments
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="Minimum confidence threshold for predictions",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=1,
        help="Return top K predictions per tweet",
    )

    # Logging arguments
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging level",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode with verbose output",
    )

    return parser


def load_model_for_inference(
    model_path: str, device: str = "auto"
) -> tuple[Any, Any, torch.device]:
    """Load trained model and tokenizer for inference.

    Args:
        model_path: Path to saved model directory
        device: Device selection (auto/cpu/cuda)

    Returns:
        Tuple of (model, tokenizer, device)

    Raises:
        FileNotFoundError: If model path doesn't exist
        RuntimeError: If model loading fails
    """
    model_path_obj = Path(model_path)

    # Validate model path
    if not model_path_obj.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    if not model_path_obj.is_dir():
        raise FileNotFoundError(f"Model path must be a directory: {model_path}")

    logger.info(f"Loading model from {model_path}")

    try:
        # Load model and tokenizer
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path_obj))
        tokenizer = AutoTokenizer.from_pretrained(str(model_path_obj))

        # Handle missing pad token
        if tokenizer.pad_token is None:
            logger.warning("Tokenizer pad_token not set, using eos_token")
            tokenizer.pad_token = tokenizer.eos_token

        # Determine device
        if device == "auto":
            device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, using CPU")
            device_obj = torch.device("cpu")
        else:
            device_obj = torch.device(device)

        logger.info(f"Using device: {device_obj}")

        # Move model to device and set to evaluation mode
        model = model.to(device_obj)
        model.eval()

        # Validate model configuration
        if hasattr(model.config, "num_labels") and model.config.num_labels != 5:
            logger.warning(
                f"Model has {model.config.num_labels} labels, "
                f"expected 5 for sentiment classification"
            )

        return model, tokenizer, device_obj

    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}") from e


def predict_single(
    text: str,
    model: Any,
    tokenizer: Any,
    preprocessor: TweetPreprocessor,
    device: torch.device,
    max_length: int = 128,
) -> dict[str, Any]:
    """Make prediction for a single tweet.

    Args:
        text: Tweet text to predict
        model: Loaded model
        tokenizer: Loaded tokenizer
        preprocessor: Tweet preprocessor
        device: Device for computation
        max_length: Maximum sequence length

    Returns:
        Dictionary with prediction results including probabilities for all 5 classes
    """
    # Preprocess text
    processed_text = preprocessor.clean_text(text)

    # Handle empty text
    if not processed_text or processed_text.isspace():
        logger.warning("Empty text after preprocessing")
        processed_text = "neutral"

    # Tokenize
    inputs = tokenizer(
        processed_text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # Move to device
    inputs = {key: val.to(device) for key, val in inputs.items()}

    # Make prediction
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)

    # Convert to numpy
    probs = probabilities.cpu().numpy()[0]

    # Get predicted class
    predicted_idx = int(np.argmax(probs))
    confidence = float(probs[predicted_idx])

    # Create result dictionary
    result = {
        "text": text,
        "processed_text": processed_text,
        "predicted_class": SENTIMENT_LABELS[predicted_idx],
        "predicted_index": predicted_idx,
        "confidence": confidence,
        "probabilities": {SENTIMENT_LABELS[i]: float(probs[i]) for i in range(5)},
    }

    return result


def predict_batch(
    texts: list[str],
    model: Any,
    tokenizer: Any,
    preprocessor: TweetPreprocessor,
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 128,
) -> list[dict[str, Any]]:
    """Make predictions for multiple tweets efficiently.

    Args:
        texts: List of tweet texts
        model: Loaded model
        tokenizer: Loaded tokenizer
        preprocessor: Tweet preprocessor
        device: Device for computation
        batch_size: Batch size for processing
        max_length: Maximum sequence length

    Returns:
        List of prediction dictionaries
    """
    results = []

    # Process texts in batches
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]

        # Preprocess batch
        processed_texts = [preprocessor.clean_text(text) for text in batch_texts]

        # Handle empty texts
        processed_texts = [
            text if text and not text.isspace() else "neutral"
            for text in processed_texts
        ]

        # Tokenize batch
        inputs = tokenizer(
            processed_texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )

        # Move to device
        inputs = {key: val.to(device) for key, val in inputs.items()}

        # Make predictions
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)

        # Convert to numpy
        probs = probabilities.cpu().numpy()

        # Process each prediction
        for text, processed_text, prob in zip(
            batch_texts, processed_texts, probs, strict=False
        ):
            predicted_idx = int(np.argmax(prob))
            confidence = float(prob[predicted_idx])

            result = {
                "text": text,
                "processed_text": processed_text,
                "predicted_class": SENTIMENT_LABELS[predicted_idx],
                "predicted_index": predicted_idx,
                "confidence": confidence,
                "probabilities": {
                    SENTIMENT_LABELS[k]: float(prob[k]) for k in range(5)
                },
            }
            results.append(result)

    return results


def format_simple_output(result: dict[str, Any]) -> str:
    """Format prediction result in simple mode.

    Args:
        result: Prediction dictionary

    Returns:
        Formatted string for simple output
    """
    return f"{result['predicted_class']} (confidence: {result['confidence']:.3f})"


def format_detailed_output(result: dict[str, Any], top_k: int = 5) -> str:
    """Format prediction result in detailed mode.

    Args:
        result: Prediction dictionary
        top_k: Number of top predictions to show

    Returns:
        Formatted string for detailed output
    """
    lines = []
    lines.append(f"Text: {result['text']}")
    lines.append(f"Predicted: {result['predicted_class']} ({result['confidence']:.3f})")
    lines.append("\nAll probabilities:")

    # Sort probabilities by value
    sorted_probs = sorted(
        result["probabilities"].items(), key=lambda x: x[1], reverse=True
    )

    # Show top K
    for i, (label, prob) in enumerate(sorted_probs[:top_k]):
        marker = "*" if i == 0 else " "
        lines.append(f"  {marker} {label:20s}: {prob:.3f}")

    return "\n".join(lines)


def format_json_output(result: dict[str, Any]) -> str:
    """Format prediction result as JSON.

    Args:
        result: Prediction dictionary

    Returns:
        JSON string
    """
    # Remove processed_text for cleaner output
    output = {k: v for k, v in result.items() if k != "processed_text"}
    return json.dumps(output, indent=2)


def save_csv_predictions(results: list[dict[str, Any]], output_file: str) -> None:
    """Save batch predictions to CSV file.

    Args:
        results: List of prediction dictionaries
        output_file: Path to output CSV file
    """
    if not results:
        logger.warning("No results to save")
        return

    # Prepare data for CSV
    rows = []
    for result in results:
        row = {
            "text": result["text"],
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
        }
        # Add probability columns
        for label in SENTIMENT_LABELS.values():
            row[f"prob_{label.lower().replace(' ', '_')}"] = result["probabilities"][
                label
            ]
        rows.append(row)

    # Write to CSV
    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    logger.info(f"Predictions saved to {output_file}")


def read_input_file(file_path: str) -> list[str]:
    """Read tweets from input file.

    Args:
        file_path: Path to input file (text or CSV)

    Returns:
        List of tweet texts

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is invalid
    """
    file_path_obj = Path(file_path)

    if not file_path_obj.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    texts = []

    # Determine file type
    if file_path_obj.suffix.lower() == ".csv":
        # Read CSV file
        try:
            df = pd.read_csv(file_path)
            # Look for text column (try common names)
            text_columns = ["text", "tweet", "OriginalTweet", "content"]
            text_col = None
            for col in text_columns:
                if col in df.columns:
                    text_col = col
                    break

            if text_col is None:
                # Use first column if no standard name found
                text_col = df.columns[0]
                logger.warning(f"Using first column '{text_col}' as text column")

            texts = df[text_col].astype(str).tolist()

        except Exception as e:
            raise ValueError(f"Failed to read CSV file: {e}") from e
    else:
        # Read as text file (one tweet per line)
        try:
            with open(file_path_obj, encoding="utf-8") as f:
                texts = [line.strip() for line in f if line.strip()]
        except Exception as e:
            raise ValueError(f"Failed to read text file: {e}") from e

    logger.info(f"Read {len(texts)} tweets from {file_path}")
    return texts


def interactive_mode(
    model: Any,
    tokenizer: Any,
    preprocessor: TweetPreprocessor,
    device: torch.device,
    output_format: str,
    confidence_threshold: float,
    top_k: int,
) -> None:
    """Run interactive prediction mode.

    Args:
        model: Loaded model
        tokenizer: Loaded tokenizer
        preprocessor: Tweet preprocessor
        device: Device for computation
        output_format: Output format for predictions
        confidence_threshold: Minimum confidence threshold
        top_k: Number of top predictions to show
    """
    print("\n" + "=" * 60)
    print("Interactive Tweet Sentiment Prediction")
    print("=" * 60)
    print("Enter tweets for sentiment analysis.")
    print("Type 'quit', 'exit', or press Ctrl+C to stop.")
    print("=" * 60 + "\n")

    while True:
        try:
            # Get input
            text = input("Tweet> ").strip()

            # Check for exit commands
            if text.lower() in ["quit", "exit", "q"]:
                print("\nExiting interactive mode.")
                break

            # Skip empty input
            if not text:
                continue

            # Make prediction
            result = predict_single(text, model, tokenizer, preprocessor, device)

            # Apply confidence threshold
            if result["confidence"] < confidence_threshold:
                print(
                    f"Warning: Low confidence ({result['confidence']:.3f}) "
                    f"below threshold ({confidence_threshold:.3f})"
                )

            # Format and display output
            if output_format == "simple":
                print(f"→ {format_simple_output(result)}")
            elif output_format == "detailed":
                print("\n" + format_detailed_output(result, top_k))
            elif output_format == "json":
                print(format_json_output(result))
            else:
                print(f"→ {format_simple_output(result)}")

            print()  # Add blank line for readability

        except KeyboardInterrupt:
            print("\n\nInterrupted. Exiting interactive mode.")
            break
        except Exception as e:
            print(f"Error processing tweet: {e}")
            continue


def main() -> None:
    """Main entry point for prediction script."""
    # Parse arguments
    parser = create_parser()
    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level, args.debug)

    try:
        # Validate input method
        if not any([args.text, args.input_file, args.stdin, args.interactive]):
            parser.error(
                "One input method required: "
                "--text, --input-file, --stdin, or --interactive"
            )

        # Load model and tokenizer
        model, tokenizer, device = load_model_for_inference(
            args.model_path, args.device
        )

        # Create preprocessor
        preprocessor = TweetPreprocessor()

        # Handle different input modes
        if args.interactive:
            # Interactive mode
            interactive_mode(
                model,
                tokenizer,
                preprocessor,
                device,
                args.output_format,
                args.confidence_threshold,
                args.top_k,
            )

        elif args.text:
            # Single text prediction
            result = predict_single(args.text, model, tokenizer, preprocessor, device)

            # Apply confidence threshold
            if result["confidence"] < args.confidence_threshold:
                logger.warning(
                    f"Confidence {result['confidence']:.3f} below threshold "
                    f"{args.confidence_threshold:.3f}"
                )

            # Format output
            if args.output_format == "simple":
                output = format_simple_output(result)
            elif args.output_format == "detailed":
                output = format_detailed_output(result, args.top_k)
            elif args.output_format == "json":
                output = format_json_output(result)
            elif args.output_format == "csv":
                # For single prediction, still create CSV
                save_csv_predictions([result], args.output_file or "predictions.csv")
                output = f"Saved to {args.output_file or 'predictions.csv'}"
            else:
                output = format_simple_output(result)

            # Output result
            if args.output_file and args.output_format != "csv":
                with open(args.output_file, "w") as f:
                    f.write(output + "\n")
                print(f"Prediction saved to {args.output_file}")
            else:
                print(output)

        elif args.stdin:
            # Read from stdin
            texts = []
            logger.info("Reading from stdin...")
            for line in sys.stdin:
                line = line.strip()
                if line:
                    texts.append(line)

            if not texts:
                logger.error("No input received from stdin")
                sys.exit(1)

            # Batch prediction
            results = predict_batch(
                texts, model, tokenizer, preprocessor, device, args.batch_size
            )

            # Filter by confidence
            if args.confidence_threshold > 0:
                results = [
                    r for r in results if r["confidence"] >= args.confidence_threshold
                ]

            # Format output
            if args.output_format == "csv":
                save_csv_predictions(results, args.output_file or "predictions.csv")
                print(f"Saved {len(results)} predictions")
            else:
                for result in results:
                    if args.output_format == "simple":
                        print(format_simple_output(result))
                    elif args.output_format == "detailed":
                        print(format_detailed_output(result, args.top_k))
                        print("-" * 40)
                    elif args.output_format == "json":
                        print(format_json_output(result))

        elif args.input_file:
            # Read from file
            texts = read_input_file(args.input_file)

            if not texts:
                logger.error("No texts found in input file")
                sys.exit(1)

            # Batch prediction
            results = predict_batch(
                texts, model, tokenizer, preprocessor, device, args.batch_size
            )

            # Filter by confidence
            if args.confidence_threshold > 0:
                original_count = len(results)
                results = [
                    r for r in results if r["confidence"] >= args.confidence_threshold
                ]
                if len(results) < original_count:
                    logger.info(
                        f"Filtered {original_count - len(results)} "
                        f"low confidence predictions"
                    )

            # Format output
            if args.output_format == "csv" or args.output_file:
                output_path = args.output_file or "predictions.csv"
                save_csv_predictions(results, output_path)
                print(f"Saved {len(results)} predictions to {output_path}")
            else:
                for result in results:
                    if args.output_format == "simple":
                        text_preview = result["text"][:50]
                        print(f"{text_preview}... → {format_simple_output(result)}")
                    elif args.output_format == "detailed":
                        print(format_detailed_output(result, args.top_k))
                        print("-" * 40)
                    elif args.output_format == "json":
                        print(format_json_output(result))

        logger.info("Prediction completed successfully")

    except KeyboardInterrupt:
        logger.info("Prediction interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        try:
            if args.debug:
                import traceback

                traceback.print_exc()
        except NameError:
            # args not defined (parsing failed), show traceback anyway
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
