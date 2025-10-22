"""
TweetTrainer module for orchestrating the complete training pipeline.

This module provides the TweetTrainer class that manages the entire training
lifecycle for 5-class tweet sentiment classification using HuggingFace Trainer
API with WandB integration.

The trainer coordinates data loading, model initialization, training configuration,
experiment tracking, and model saving with proper error handling and logging.

Example:
    Basic usage with configuration objects:
        >>> data_config = DataConfig()
        >>> model_config = ModelConfig()
        >>> training_config = TrainingConfig()
        >>> trainer = TweetTrainer(data_config, model_config, training_config)
        >>> results = trainer.train("data/splits")

    Factory function usage:
        >>> trainer = create_trainer_from_configs(
        ...     data_config, model_config, training_config
        ... )
        >>> results = trainer.train("data/splits")
"""

import logging
from pathlib import Path
from typing import Any

import torch
from transformers import (
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

import wandb
from tweet_classifier.config import DataConfig, ModelConfig, TrainingConfig
from tweet_classifier.constants import NUM_SENTIMENT_CLASSES, SENTIMENT_LABELS
from tweet_classifier.data.dataset import TweetDataset, create_datasets_from_splits
from tweet_classifier.models.classifier import TweetClassifier
from tweet_classifier.models.metrics import compute_metrics
from tweet_classifier.training.callbacks import create_callbacks

logger = logging.getLogger(__name__)


class TweetTrainer:
    """
    Orchestrates the complete training pipeline for tweet sentiment classification.

    This class manages data loading, model initialization, training configuration,
    and experiment tracking through WandB integration. It provides a high-level
    interface for training transformer models on 5-class sentiment classification.

    Attributes:
        data_config: Configuration for data processing and loading
        model_config: Configuration for model architecture
        training_config: Configuration for training hyperparameters
        device: Device for model execution (cuda/cpu)
        wandb_initialized: Whether WandB has been initialized
    """

    def __init__(
        self,
        data_config: DataConfig,
        model_config: ModelConfig,
        training_config: TrainingConfig,
    ):
        """
        Initialize the TweetTrainer with configuration objects.

        Args:
            data_config: Data processing and loading configuration
            model_config: Model architecture configuration
            training_config: Training hyperparameters and settings

        Raises:
            ValueError: If configurations are invalid or incompatible
        """
        # Store configurations
        self.data_config = data_config
        self.model_config = model_config
        self.training_config = training_config

        # Validate configurations
        self._validate_configurations()

        # Set up device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Initialize state
        self.wandb_initialized = False

        # Initialize logging for this class
        logger.info("TweetTrainer initialized successfully")

    def _validate_configurations(self) -> None:
        """
        Validate all configuration parameters for consistency.

        Raises:
            ValueError: If configurations are invalid or incompatible
        """
        # Validate model configuration for 5-class classification
        if self.model_config.num_labels != NUM_SENTIMENT_CLASSES:
            raise ValueError(
                f"Model configured for {self.model_config.num_labels} labels "
                f"but dataset has {NUM_SENTIMENT_CLASSES} sentiment classes"
            )

        # Validate that max_length is consistent between configs
        if self.data_config.max_length != self.model_config.max_length:
            logger.warning(
                f"Data config max_length ({self.data_config.max_length}) differs "
                f"from model config max_length ({self.model_config.max_length}). "
                f"Using data config value."
            )
            self.model_config.max_length = self.data_config.max_length

        # Validate training configuration
        if self.training_config.learning_rate <= 0:
            raise ValueError(
                f"Learning rate must be positive, "
                f"got {self.training_config.learning_rate}"
            )

        logger.info("Configuration validation completed successfully")

    def setup_experiment(self) -> None:
        """
        Initialize WandB tracking and experiment metadata.

        This method must be called before creating TrainingArguments to ensure
        proper experiment tracking. It initializes WandB with project configuration
        and logs all relevant hyperparameters.

        Raises:
            Exception: If WandB initialization fails
        """
        if self.wandb_initialized:
            logger.warning("WandB already initialized, skipping setup")
            return

        if "wandb" not in self.training_config.report_to:
            logger.info("WandB not in report_to list, skipping WandB setup")
            return

        try:
            # Get WandB settings from environment variables if available
            import os

            # Check if WandB API key is set
            if not os.getenv("WANDB_API_KEY"):
                logger.warning(
                    "WANDB_API_KEY not found in environment. Skipping WandB initialization. "
                    "Set WANDB_API_KEY in .env file or environment to enable tracking."
                )
                # Remove wandb from report_to to continue without it
                if "wandb" in self.training_config.report_to:
                    self.training_config.report_to.remove("wandb")
                return

            wandb_project = os.getenv(
                "WANDB_PROJECT", self.training_config.wandb_project
            )
            wandb_entity = os.getenv("WANDB_ENTITY", None)

            entity_str = f" (entity: {wandb_entity})" if wandb_entity else ""
            logger.info(f"Initializing WandB project: {wandb_project}{entity_str}")

            # Prepare configuration for WandB
            wandb_config = {
                # Model configuration
                "model_name": self.model_config.model_name,
                "num_labels": self.model_config.num_labels,
                "max_length": self.model_config.max_length,
                "dropout_rate": self.model_config.dropout_rate,
                # Data configuration
                "train_split": self.data_config.train_split,
                "val_split": self.data_config.val_split,
                "test_split": self.data_config.test_split,
                "random_seed": self.data_config.random_seed,
                "batch_size": self.data_config.batch_size,
                # Training configuration
                "num_epochs": self.training_config.num_epochs,
                "learning_rate": self.training_config.learning_rate,
                "weight_decay": self.training_config.weight_decay,
                "warmup_steps": self.training_config.warmup_steps,
                "per_device_train_batch_size": (
                    self.training_config.per_device_train_batch_size
                ),
                "per_device_eval_batch_size": (
                    self.training_config.per_device_eval_batch_size
                ),
                "gradient_accumulation_steps": (
                    self.training_config.gradient_accumulation_steps
                ),
                "fp16": self.training_config.fp16,
                # Hardware information
                "device": str(self.device),
                "gpu_available": torch.cuda.is_available(),
                "gpu_count": (
                    torch.cuda.device_count() if torch.cuda.is_available() else 0
                ),
            }

            # Add GPU name if available
            if torch.cuda.is_available():
                wandb_config["gpu_name"] = torch.cuda.get_device_name(0)

            # Initialize WandB
            init_kwargs = {
                "project": wandb_project,
                "name": self.training_config.wandb_run_name,
                "config": wandb_config,
                "tags": ["tweet-sentiment", "5-class", "transformers"],
                "notes": "Fine-tuning transformer for 5-class tweet sentiment classification",
            }

            # Add entity if specified in environment
            if wandb_entity:
                init_kwargs["entity"] = wandb_entity

            wandb.init(**init_kwargs)

            self.wandb_initialized = True
            logger.info(f"WandB initialized successfully. Run: {wandb.run.name}")

        except Exception as e:
            logger.error(f"Failed to initialize WandB: {e}")
            # Remove wandb from report_to to continue without it
            if "wandb" in self.training_config.report_to:
                self.training_config.report_to.remove("wandb")
            raise

    def load_datasets(
        self, splits_dir: str | Path, tokenizer: Any
    ) -> dict[str, TweetDataset]:
        """
        Load train, validation, and test datasets from splits directory.

        Args:
            splits_dir: Directory containing train.csv, val.csv, test.csv files
            tokenizer: HuggingFace tokenizer for dataset creation

        Returns:
            Dictionary containing 'train', 'val', and optionally 'test' datasets

        Raises:
            FileNotFoundError: If required split files are missing
            ValueError: If datasets are empty or invalid
        """
        splits_dir = Path(splits_dir)
        logger.info(f"Loading datasets from {splits_dir}")

        # Validate splits directory exists
        if not splits_dir.exists():
            raise FileNotFoundError(f"Splits directory not found: {splits_dir}")

        try:
            # Load datasets using existing function
            datasets = create_datasets_from_splits(
                splits_dir=splits_dir,
                tokenizer=tokenizer,
                config=self.data_config,
                load_test=True,
            )

            # Validate datasets
            for split_name, dataset in datasets.items():
                if len(dataset) == 0:
                    raise ValueError(f"{split_name} dataset is empty")

            logger.info(
                f"Datasets loaded successfully - Train: {len(datasets['train'])}, "
                f"Val: {len(datasets['val'])}, "
                f"Test: {len(datasets.get('test', []))}"
            )

            return datasets

        except Exception as e:
            logger.error(f"Failed to load datasets: {e}")
            raise

    def initialize_model_and_tokenizer(self) -> tuple[Any, Any]:
        """
        Load and configure model and tokenizer for 5-class classification.

        Returns:
            Tuple of (model, tokenizer) ready for training

        Raises:
            Exception: If model or tokenizer initialization fails
        """
        try:
            logger.info(f"Initializing model: {self.model_config.model_name}")

            # Initialize TweetClassifier which handles model and tokenizer setup
            classifier = TweetClassifier(config=self.model_config)

            # Get model and tokenizer
            model = classifier.model
            tokenizer = classifier.tokenizer

            # Ensure model is on correct device
            if model is not None:
                model = model.to(self.device)

            # Validate model configuration
            if model is not None and hasattr(model, "config"):
                if model.config.num_labels != self.model_config.num_labels:
                    logger.warning(
                        f"Model num_labels ({model.config.num_labels}) differs from "
                        f"config ({self.model_config.num_labels})"
                    )

            param_count = (
                sum(p.numel() for p in model.parameters()) if model is not None else 0
            )
            logger.info(
                f"Model and tokenizer initialized successfully. "
                f"Model has {param_count} parameters"
            )

            return model, tokenizer

        except Exception as e:
            logger.error(f"Failed to initialize model and tokenizer: {e}")
            raise

    def get_training_arguments(self) -> TrainingArguments:
        """
        Create TrainingArguments from configuration.

        Returns:
            Configured TrainingArguments instance

        Raises:
            ValueError: If training configuration is invalid
        """
        try:
            # Create output directory
            output_dir = Path(self.model_config.model_save_path)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Prepare run name for WandB
            run_name = None
            if self.wandb_initialized and wandb.run:
                run_name = f"tweet-classifier-{wandb.run.id}"

            training_args = TrainingArguments(
                # Output and logging
                output_dir=str(output_dir),
                logging_dir=str(output_dir / "logs"),
                logging_steps=self.training_config.logging_steps,
                # Training parameters
                num_train_epochs=self.training_config.num_epochs,
                per_device_train_batch_size=self.training_config.per_device_train_batch_size,
                per_device_eval_batch_size=self.training_config.per_device_eval_batch_size,
                gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
                # Optimization
                learning_rate=self.training_config.learning_rate,
                weight_decay=self.training_config.weight_decay,
                warmup_steps=self.training_config.warmup_steps,
                # Evaluation and saving
                eval_strategy="epoch",
                save_strategy="epoch",
                save_steps=self.training_config.save_steps,
                eval_steps=self.training_config.eval_steps,
                save_total_limit=self.training_config.save_total_limit,
                load_best_model_at_end=self.training_config.load_best_model_at_end,
                metric_for_best_model=self.training_config.metric_for_best_model,
                greater_is_better=self.training_config.greater_is_better,
                # Performance optimizations
                fp16=self.training_config.fp16,
                dataloader_num_workers=self.training_config.dataloader_num_workers,
                dataloader_pin_memory=True,
                remove_unused_columns=self.training_config.remove_unused_columns,
                # Experiment tracking
                report_to=self.training_config.report_to,
                run_name=run_name,
                # Misc
                push_to_hub=False,
                seed=self.data_config.random_seed,
            )

            logger.info("TrainingArguments created successfully")
            return training_args

        except Exception as e:
            logger.error(f"Failed to create TrainingArguments: {e}")
            raise

    def create_trainer(
        self,
        model: Any,
        tokenizer: Any,
        datasets: dict[str, TweetDataset],
    ) -> Trainer:
        """
        Create and configure HuggingFace Trainer.

        Args:
            model: The model to train
            tokenizer: Tokenizer for the model
            datasets: Dictionary with train/val datasets

        Returns:
            Configured Trainer instance

        Raises:
            ValueError: If required datasets are missing
            Exception: If trainer creation fails
        """
        # Validate required datasets
        if "train" not in datasets:
            raise ValueError("Training dataset is required")
        if "val" not in datasets:
            raise ValueError("Validation dataset is required")

        try:
            # Get datasets (they should already have tokenizer set)
            train_dataset = datasets["train"]
            val_dataset = datasets["val"]

            # Create data collator with dynamic padding
            data_collator = DataCollatorWithPadding(
                tokenizer=tokenizer,
                padding=True,
                max_length=self.data_config.max_length,
            )

            # Get training arguments
            training_args = self.get_training_arguments()

            # Create callbacks using the factory function
            callbacks = create_callbacks(self.training_config)

            # Add early stopping if configured
            if self.training_config.early_stopping_patience > 0:
                early_stopping = EarlyStoppingCallback(
                    early_stopping_patience=self.training_config.early_stopping_patience,
                    early_stopping_threshold=self.training_config.early_stopping_threshold,
                )
                callbacks.append(early_stopping)

            # Create trainer
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                data_collator=data_collator,
                compute_metrics=compute_metrics,
                callbacks=callbacks,
            )

            logger.info(
                f"Trainer created successfully with {len(train_dataset)} training "
                f"and {len(val_dataset)} validation samples"
            )

            return trainer

        except Exception as e:
            logger.error(f"Failed to create trainer: {e}")
            raise

    def train(
        self,
        splits_dir: str | Path,
        resume_from_checkpoint: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute complete training pipeline.

        Args:
            splits_dir: Directory containing data splits
            resume_from_checkpoint: Optional checkpoint path to resume from

        Returns:
            Dictionary containing training results and metrics

        Raises:
            Exception: If training pipeline fails at any stage
        """
        try:
            logger.info("Starting complete training pipeline")

            # Step 1: Setup experiment tracking
            self.setup_experiment()

            # Step 2: Initialize model and tokenizer
            model, tokenizer = self.initialize_model_and_tokenizer()

            # Step 3: Load datasets with tokenizer
            datasets = self.load_datasets(splits_dir, tokenizer)

            # Step 4: Create trainer
            trainer = self.create_trainer(model, tokenizer, datasets)

            # Step 5: Train model
            logger.info("Starting model training")

            # Clear CUDA cache before training
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

            # Step 6: Save model artifacts
            self.save_model_artifacts(trainer, self.model_config.model_save_path)

            # Step 7: Evaluate on test set if available
            test_metrics = {}
            if "test" in datasets and len(datasets["test"]) > 0:
                logger.info("Evaluating on test set")
                test_metrics = trainer.evaluate(eval_dataset=datasets["test"])

            # Step 8: Cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Prepare results
            results = {
                "train_results": train_result,
                "test_metrics": test_metrics,
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
                "final_metrics": (
                    trainer.state.log_history[-1] if trainer.state.log_history else {}
                ),
            }

            logger.info("Training pipeline completed successfully")

            # Log final results to WandB
            if self.wandb_initialized:
                # Use summary for boolean flags instead of log
                wandb.run.summary["training_completed"] = True
                if test_metrics:
                    # Log test metrics properly
                    for key, value in test_metrics.items():
                        if isinstance(value, (int, float)):
                            wandb.run.summary[f"final_test/{key}"] = value

            return results

        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")

            # Cleanup on failure
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raise

    def save_model_artifacts(self, trainer: Trainer, output_dir: str | Path) -> None:
        """
        Save trained model, tokenizer, and metadata.

        Args:
            trainer: Trained HuggingFace trainer
            output_dir: Directory to save artifacts

        Raises:
            Exception: If saving fails
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            logger.info(f"Saving model artifacts to {output_dir}")

            # Save model and tokenizer
            trainer.save_model(str(output_dir))

            # Save training configuration
            config_path = output_dir / "training_config.json"
            import json

            config_data = {
                "data_config": self.data_config.__dict__,
                "model_config": self.model_config.__dict__,
                "training_config": self.training_config.__dict__,
                "sentiment_labels": SENTIMENT_LABELS,
                "num_classes": NUM_SENTIMENT_CLASSES,
            }

            with open(config_path, "w") as f:
                json.dump(config_data, f, indent=2, default=str)

            # Log model as WandB artifact if initialized
            if self.wandb_initialized:
                try:
                    artifact = wandb.Artifact(
                        name="tweet-classifier-model",
                        type="model",
                        description="Fine-tuned tweet sentiment classifier",
                        metadata={
                            "model_name": self.model_config.model_name,
                            "num_labels": self.model_config.num_labels,
                            "framework": "transformers",
                        },
                    )
                    artifact.add_dir(str(output_dir))
                    wandb.log_artifact(artifact)
                    logger.info("Model logged to WandB as artifact")
                except Exception as e:
                    logger.warning(f"Failed to log model to WandB: {e}")

            logger.info("Model artifacts saved successfully")

        except Exception as e:
            logger.error(f"Failed to save model artifacts: {e}")
            raise


def create_trainer_from_configs(
    data_config: DataConfig,
    model_config: ModelConfig,
    training_config: TrainingConfig,
) -> TweetTrainer:
    """
    Factory function to create a TweetTrainer from configuration objects.

    This function provides a convenient way to create a TweetTrainer instance
    from configuration objects with proper validation.

    Args:
        data_config: Data processing configuration
        model_config: Model architecture configuration
        training_config: Training hyperparameters configuration

    Returns:
        Configured TweetTrainer instance

    Raises:
        ValueError: If configurations are invalid

    Example:
        >>> data_config = DataConfig()
        >>> model_config = ModelConfig()
        >>> training_config = TrainingConfig()
        >>> trainer = create_trainer_from_configs(
        ...     data_config, model_config, training_config
        ... )
        >>> results = trainer.train("data/splits")
    """
    return TweetTrainer(data_config, model_config, training_config)
