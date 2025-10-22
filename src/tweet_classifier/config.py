"""
Configuration classes for the tweet classifier project.

This module provides dataclasses for managing configuration across different
components of the tweet sentiment classification system.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data processing and dataset management.

    This class manages all data-related configurations including file paths,
    data splits, and preprocessing parameters for the 5-class sentiment
    classification task.

    Attributes:
        raw_data_path: Path to the raw tweet data CSV file
        processed_data_path: Path where processed data will be saved
        splits_dir: Directory for storing train/val/test splits
        train_split: Proportion of data for training (0.0-1.0)
        val_split: Proportion of data for validation (0.0-1.0)
        test_split: Proportion of data for testing (0.0-1.0)
        random_seed: Random seed for reproducible data splits
        text_column: Name of the column containing tweet text
        label_column: Name of the column containing sentiment labels
        max_length: Maximum sequence length for tokenization
        batch_size: Batch size for data loading
    """

    raw_data_path: str = "data/raw/corona_tweets.csv"
    processed_data_path: str = "data/processed/processed_tweets.csv"
    splits_dir: str = "data/splits"
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42
    text_column: str = "OriginalTweet"
    label_column: str = "Sentiment"
    max_length: int = 128
    batch_size: int = 16

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Validate split ratios sum to 1.0
        total_split = self.train_split + self.val_split + self.test_split
        if abs(total_split - 1.0) > 1e-6:
            raise ValueError(f"Data splits must sum to 1.0, got {total_split}")

        # Create directories if they don't exist
        for path_attr in ["processed_data_path", "splits_dir"]:
            path_str = getattr(self, path_attr)
            path_obj = Path(path_str)
            if path_attr == "processed_data_path":
                path_obj.parent.mkdir(parents=True, exist_ok=True)
            else:
                path_obj.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """Configuration for model architecture and setup.

    This class manages model-related configurations including the base model,
    architecture parameters, and file paths for model artifacts.

    Attributes:
        model_name: HuggingFace model identifier
        num_labels: Number of classification labels (5 for sentiment classes)
        cache_dir: Directory for caching downloaded models
        max_length: Maximum sequence length for model input
        model_save_path: Path where trained model will be saved
        tokenizer_save_path: Path where tokenizer will be saved
        ignore_mismatched_sizes: Whether to ignore size mismatches when loading
        dropout_rate: Dropout rate for regularization
    """

    model_name: str = "distilbert-base-uncased"
    num_labels: int = 5
    cache_dir: str = "models/cache"
    max_length: int = 128
    model_save_path: str = "models/best_model"
    tokenizer_save_path: str = "models/tokenizer"
    ignore_mismatched_sizes: bool = True
    dropout_rate: float = 0.1

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Validate num_labels for 5-class classification
        if self.num_labels != 5:
            raise ValueError(
                f"num_labels must be 5 for 5-class sentiment "
                f"classification, got {self.num_labels}"
            )

        # Create model directories if they don't exist
        for path_attr in ["cache_dir", "model_save_path", "tokenizer_save_path"]:
            path_str = getattr(self, path_attr)
            Path(path_str).mkdir(parents=True, exist_ok=True)


@dataclass
class TrainingConfig:
    """Configuration for training process and hyperparameters.

    This class manages all training-related configurations including
    hyperparameters, logging settings, and experiment tracking.

    Attributes:
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimization
        weight_decay: Weight decay for regularization
        warmup_steps: Number of warmup steps for learning rate scheduling
        logging_steps: Frequency of logging training metrics
        eval_steps: Frequency of evaluation during training
        save_steps: Frequency of model checkpointing
        save_total_limit: Maximum number of checkpoints to keep
        load_best_model_at_end: Whether to load best model after training
        metric_for_best_model: Metric to use for best model selection
        greater_is_better: Whether higher metric values are better
        per_device_train_batch_size: Batch size per device for training
        per_device_eval_batch_size: Batch size per device for evaluation
        gradient_accumulation_steps: Steps to accumulate gradients
        fp16: Whether to use mixed precision training
        dataloader_num_workers: Number of workers for data loading
        remove_unused_columns: Whether to remove unused columns from dataset
        wandb_project: Weights & Biases project name
        wandb_run_name: Optional run name for W&B
        wandb_log_model: When to log models to W&B
        report_to: List of services to report metrics to
        early_stopping_patience: Patience for early stopping
        early_stopping_threshold: Threshold for early stopping
    """

    num_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 500
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_f1_weighted"
    greater_is_better: bool = True
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    dataloader_num_workers: int = 4
    remove_unused_columns: bool = False

    # WandB Configuration
    wandb_project: str = "tweet-classifier"
    wandb_run_name: str | None = None
    wandb_log_model: str = "end"
    report_to: list[str] = field(default_factory=lambda: ["wandb"])

    # Early Stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Validate learning rate
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )

        # Validate batch sizes
        if self.per_device_train_batch_size <= 0:
            raise ValueError(
                f"per_device_train_batch_size must be positive, "
                f"got {self.per_device_train_batch_size}"
            )
        if self.per_device_eval_batch_size <= 0:
            raise ValueError(
                f"per_device_eval_batch_size must be positive, "
                f"got {self.per_device_eval_batch_size}"
            )


def _override_data_config(config: DataConfig) -> None:
    """Override DataConfig with environment variables."""
    if raw_data_path := os.getenv("RAW_DATA_PATH"):
        config.raw_data_path = raw_data_path
    if processed_data_path := os.getenv("PROCESSED_DATA_PATH"):
        config.processed_data_path = processed_data_path
    if splits_dir := os.getenv("SPLITS_DIR"):
        config.splits_dir = splits_dir
    if random_seed := os.getenv("RANDOM_SEED"):
        config.random_seed = int(random_seed)
    if max_length := os.getenv("MAX_LENGTH"):
        config.max_length = int(max_length)
    if batch_size := os.getenv("BATCH_SIZE"):
        config.batch_size = int(batch_size)


def _override_model_config(config: ModelConfig) -> None:
    """Override ModelConfig with environment variables."""
    if model_name := os.getenv("MODEL_NAME"):
        config.model_name = model_name
    if cache_dir := os.getenv("CACHE_DIR"):
        config.cache_dir = cache_dir
    if model_save_path := os.getenv("MODEL_SAVE_PATH"):
        config.model_save_path = model_save_path
    if tokenizer_save_path := os.getenv("TOKENIZER_SAVE_PATH"):
        config.tokenizer_save_path = tokenizer_save_path


def _override_training_config(config: TrainingConfig) -> None:
    """Override TrainingConfig with environment variables."""
    if num_epochs := os.getenv("NUM_EPOCHS"):
        config.num_epochs = int(num_epochs)
    if learning_rate := os.getenv("LEARNING_RATE"):
        config.learning_rate = float(learning_rate)
    if wandb_project := os.getenv("WANDB_PROJECT"):
        config.wandb_project = wandb_project
    if wandb_run_name := os.getenv("WANDB_RUN_NAME"):
        config.wandb_run_name = wandb_run_name


def load_config_from_env() -> tuple[DataConfig, ModelConfig, TrainingConfig]:
    """Load configuration from environment variables.

    This function creates configuration instances and overrides default values
    with environment variables when available.

    Returns:
        Tuple of (DataConfig, ModelConfig, TrainingConfig) instances
    """
    data_config = DataConfig()
    model_config = ModelConfig()
    training_config = TrainingConfig()

    _override_data_config(data_config)
    _override_model_config(model_config)
    _override_training_config(training_config)

    return data_config, model_config, training_config
