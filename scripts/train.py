"""
Main training script for tweet sentiment classifier.

This script provides a command-line interface for training the 5-class
tweet sentiment classification model with full configuration support,
WandB integration, and comprehensive artifact saving.

Usage:
    python scripts/train.py --config configs/base_config.yaml
    python scripts/train.py --config configs/distilbert_config.yaml \\
        --output-dir models/experiment_1
    python scripts/train.py --config configs/base_config.yaml \\
        --wandb-project tweet-sentiment-v2
    python scripts/train.py --config configs/base_config.yaml \\
        --debug --log-level DEBUG
    python scripts/train.py --config configs/base_config.yaml \\
        --resume-from models/checkpoints/checkpoint-1000
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

import wandb

# Load environment variables from .env file
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # dotenv not installed, environment variables must be set manually
    pass

from tweet_classifier.config import DataConfig, ModelConfig, TrainingConfig
from tweet_classifier.data.preprocessing import TweetPreprocessor
from tweet_classifier.data.splitter import create_data_splits
from tweet_classifier.training.trainer import TweetTrainer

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
            logging.StreamHandler(sys.stdout),
        ],
    )

    # Reduce verbosity of some loggers
    if not debug:
        logging.getLogger("transformers").setLevel(logging.WARNING)
        logging.getLogger("wandb").setLevel(logging.WARNING)
        logging.getLogger("torch").setLevel(logging.WARNING)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser with all CLI options.

    Returns:
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description="Train tweet sentiment classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--config", required=True, type=str, help="Path to YAML configuration file"
    )

    # Optional arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for trained model and artifacts",
    )
    parser.add_argument(
        "--wandb-project", type=str, default=None, help="WandB project name override"
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable debug mode with verbose logging"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without running training",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")

    return parser


def load_config(config_path: str, args: argparse.Namespace) -> dict[str, Any]:
    """Load and merge configuration from YAML file and CLI arguments.

    Args:
        config_path: Path to YAML configuration file
        args: Parsed command line arguments

    Returns:
        Merged configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid YAML
    """
    config_path_obj = Path(config_path)
    if not config_path_obj.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path_obj}")

    logger.info(f"Loading configuration from {config_path_obj}")

    try:
        with open(config_path_obj) as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing YAML configuration: {e}") from e

    if config is None:
        config = {}

    # Merge CLI arguments into configuration
    config = merge_config_with_args(config, args, config_path_obj.parent)

    return config


def _resolve_config_paths(config: dict[str, Any], config_dir: Path) -> None:
    """Resolve relative paths in config relative to config file location."""
    for section_name, section in config.items():
        if isinstance(section, dict):
            for key, value in section.items():
                if isinstance(value, str) and key.endswith(("_path", "_dir")):
                    value_path = Path(value)
                    if not value_path.is_absolute():
                        # Resolve relative to config file directory
                        resolved_path = (config_dir / value_path).resolve()
                        config[section_name][key] = str(resolved_path)


def _apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Apply CLI argument overrides to configuration."""
    if args.output_dir:
        config.setdefault("training", {})["output_dir"] = args.output_dir

    if args.wandb_project:
        config.setdefault("training", {})["wandb_project"] = args.wandb_project

    if args.seed:
        for section_name in ["data", "training"]:
            config.setdefault(section_name, {})["random_seed"] = args.seed

    if args.resume_from:
        config.setdefault("training", {})["resume_from_checkpoint"] = args.resume_from


def merge_config_with_args(
    config: dict[str, Any], args: argparse.Namespace, config_dir: Path
) -> dict[str, Any]:
    """Merge CLI arguments into configuration dictionary.

    Args:
        config: Configuration dictionary from YAML
        args: Parsed command line arguments
        config_dir: Directory containing config file for relative path resolution

    Returns:
        Updated configuration dictionary
    """
    # Resolve relative paths in config relative to config file location
    _resolve_config_paths(config, config_dir)

    # Override with CLI arguments
    _apply_cli_overrides(config, args)

    return config


def validate_config(config: dict[str, Any]) -> None:
    """Validate configuration structure and requirements.

    Args:
        config: Configuration dictionary to validate

    Raises:
        ValueError: If configuration is invalid
    """
    required_sections = ["data", "model", "training"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")

    # Validate data paths exist
    data_config = config.get("data", {})
    raw_data_path = data_config.get("raw_data_path")
    if raw_data_path and not Path(raw_data_path).exists():
        raise ValueError(f"Raw data file not found: {raw_data_path}")

    logger.info("Configuration validation passed")


def create_config_objects(
    config: dict[str, Any],
) -> tuple[DataConfig, ModelConfig, TrainingConfig]:
    """Create configuration dataclass instances from dictionary.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (DataConfig, ModelConfig, TrainingConfig) instances
    """
    data_config = DataConfig(**config.get("data", {}))
    model_config = ModelConfig(**config.get("model", {}))
    training_config = TrainingConfig(**config.get("training", {}))

    return data_config, model_config, training_config


def setup_data_pipeline(data_config: DataConfig) -> TweetPreprocessor:
    """Initialize data preprocessing pipeline.

    Args:
        data_config: Data configuration object

    Returns:
        Configured TweetPreprocessor instance
    """
    logger.info("Setting up data preprocessing pipeline")

    preprocessor = TweetPreprocessor(
        remove_urls=True,
        remove_mentions=False,
        remove_hashtags=False,
        handle_emojis=True,
        normalize_whitespace=True,
    )

    logger.info("Data preprocessing pipeline ready")
    return preprocessor


def prepare_data_splits(
    data_config: DataConfig, preprocessor: TweetPreprocessor
) -> str:
    """Prepare data splits and return the splits directory path.

    Args:
        data_config: Data configuration object
        preprocessor: Configured preprocessing pipeline

    Returns:
        Path to the directory containing data splits
    """
    logger.info("Creating data splits")

    # Load raw data
    import pandas as pd

    df = pd.read_csv(data_config.raw_data_path)
    logger.info(f"Loaded {len(df)} tweets from {data_config.raw_data_path}")

    # Preprocess the data
    df_processed = preprocessor.process_dataframe(
        df, text_column=data_config.text_column, output_column="processed_text"
    )
    logger.info("Data preprocessing completed")

    # Create data splits
    create_data_splits(
        df=df_processed, config=data_config, save_splits=True, return_splits=False
    )

    logger.info(f"Data splits created in: {data_config.splits_dir}")
    return str(data_config.splits_dir)


def setup_trainer(
    data_config: DataConfig,
    model_config: ModelConfig,
    training_config: TrainingConfig,
) -> TweetTrainer:
    """Initialize trainer with configuration.

    Args:
        data_config: Data configuration object
        model_config: Model configuration object
        training_config: Training configuration object

    Returns:
        Configured TweetTrainer instance
    """
    logger.info("Setting up trainer")

    # Initialize trainer
    trainer = TweetTrainer(
        data_config=data_config,
        model_config=model_config,
        training_config=training_config,
    )

    logger.info("Trainer initialized successfully")
    return trainer


def train_model(
    trainer: TweetTrainer,
    splits_dir: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute training and return final metrics.

    Args:
        trainer: Configured trainer
        splits_dir: Directory containing data splits
        output_dir: Output directory for artifacts

    Returns:
        Dictionary containing final training metrics
    """
    logger.info("Starting model training")

    try:
        # Train the model using the trainer's own method
        final_metrics = trainer.train(
            splits_dir=splits_dir,
            resume_from_checkpoint=None,
        )

        logger.info("Training completed successfully")

        # Log final metrics
        logger.info("Final metrics:")
        for metric, value in final_metrics.items():
            if isinstance(value, float):
                logger.info(f"  {metric}: {value:.4f}")
            elif isinstance(value, dict):
                logger.info(f"  {metric}: {value}")
            else:
                logger.info(f"  {metric}: {value}")

        return dict(final_metrics)

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        # The trainer handles its own cleanup and checkpointing
        logger.info("Training state saved by trainer before interruption")
        raise
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise


def save_artifacts(
    metrics: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    """Save training artifacts (model is saved by trainer).

    Args:
        metrics: Final training metrics
        config: Full configuration used for training
        output_dir: Output directory for artifacts
    """
    logger.info(f"Saving training artifacts to {output_dir}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics
    metrics_file = output_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info(f"Metrics saved to {metrics_file}")

    # Save configuration snapshot
    config_file = output_dir / "config.yaml"
    with open(config_file, "w") as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    logger.info(f"Configuration saved to {config_file}")

    logger.info("Training artifacts saved successfully")


def main() -> None:
    """Main entry point for training script."""
    try:
        # Parse arguments
        args = create_parser().parse_args()

        # Setup logging
        setup_logging(args.log_level, args.debug)
        logger.info("Starting tweet sentiment classifier training")

        # Load and validate configuration
        config = load_config(args.config, args)
        validate_config(config)

        # Handle dry-run mode
        if args.dry_run:
            logger.info("Dry-run mode: Configuration validation completed successfully")
            return

        # Create configuration objects
        data_config, model_config, training_config = create_config_objects(config)

        # Set random seeds for reproducibility
        torch.manual_seed(data_config.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(data_config.random_seed)

        # Setup output directory
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            output_dir = Path(model_config.model_save_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Setup data pipeline
        # Note: WandB will be initialized by TweetTrainer.setup_experiment()
        # which handles environment variable overrides
        preprocessor = setup_data_pipeline(data_config)
        splits_dir = prepare_data_splits(data_config, preprocessor)

        # Setup trainer
        trainer = setup_trainer(data_config, model_config, training_config)

        # Train model
        final_metrics = train_model(trainer, splits_dir, output_dir)

        # Save artifacts
        save_artifacts(final_metrics, config, output_dir)

        # Cleanup WandB
        if "wandb" in training_config.report_to:
            wandb.finish()

        logger.info("Training pipeline completed successfully")

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}")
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
