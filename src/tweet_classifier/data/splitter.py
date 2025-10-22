"""
Data splitting utilities for coronavirus tweet sentiment classification.

This module provides comprehensive data splitting capabilities specifically
designed for 5-class sentiment classification. It handles stratified splitting
to maintain class distribution across train/validation/test sets while
providing robust error handling and validation.

The module ensures reproducible splits using random seeds and integrates
seamlessly with the project's configuration system through DataConfig.

Example:
    Basic usage:
        >>> from tweet_classifier.data.splitter import create_data_splits
        >>> from tweet_classifier.config import DataConfig
        >>> import pandas as pd
        >>>
        >>> df = pd.read_csv("data/processed/processed_tweets.csv")
        >>> config = DataConfig()
        >>> splits = create_data_splits(df, config)
        >>> print(f"Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")

    File-based usage:
        >>> splits = create_data_splits(df, config, save_splits=True)
        >>> # Later, load the splits
        >>> loaded_splits = load_data_splits("data/splits")
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tweet_classifier.config import DataConfig

logger = logging.getLogger(__name__)


def create_data_splits(
    df: pd.DataFrame,
    config: DataConfig,
    save_splits: bool = True,
    return_splits: bool = True,
) -> dict[str, pd.DataFrame] | None:
    """
    Create stratified train/validation/test splits for 5-class sentiment classification.

    This function implements a two-step stratified splitting approach to maintain
    class distribution across all splits. First, it separates the test set, then
    splits the remaining data into train and validation sets.

    Args:
        df: Input DataFrame with preprocessed tweets and sentiment labels
        config: DataConfig instance containing split ratios, paths, and column names
        save_splits: Whether to save splits to CSV files in the splits directory
        return_splits: Whether to return the splits as DataFrames

    Returns:
        Dictionary with 'train', 'val', 'test' DataFrames if return_splits=True,
        otherwise None

    Raises:
        ValueError: If split ratios are invalid or insufficient samples per class
        KeyError: If required columns are missing from DataFrame

    Example:
        >>> config = DataConfig()
        >>> df = pd.read_csv("data/processed/processed_tweets.csv")
        >>> splits = create_data_splits(df, config)
        >>> print(f"Split sizes: {[len(split) for split in splits.values()]}")
    """
    # Validate inputs
    _validate_dataframe(df, config)
    _validate_split_ratios(config)

    # Check for duplicates before splitting
    text_col_for_dedup = None
    for col in ["processed_text", config.text_column, "OriginalTweet", "text"]:
        if col in df.columns:
            text_col_for_dedup = col
            break

    if text_col_for_dedup:
        duplicate_count = df.duplicated(subset=[text_col_for_dedup]).sum()
        if duplicate_count > 0:
            logger.warning(
                f"Found {duplicate_count} duplicate tweets ({duplicate_count / len(df) * 100:.2f}% of dataset) "
                f"based on '{text_col_for_dedup}' column. "
                f"Consider removing duplicates before splitting to prevent data leakage."
            )
            # Optionally show some examples
            duplicates = df[df.duplicated(subset=[text_col_for_dedup], keep=False)]
            if len(duplicates) > 0:
                logger.debug(
                    f"Example duplicate text: '{duplicates[text_col_for_dedup].iloc[0][:100]}...'"
                )
    else:
        logger.warning("No text column found for duplicate detection")

    # Extract features and labels
    X = df.drop(columns=[config.label_column])
    y = df[config.label_column]

    # Check minimum samples per class for stratification
    class_counts = y.value_counts()
    min_samples = class_counts.min()
    min_required = 3  # Need at least 3 for two splits with stratification

    if min_samples < min_required:
        raise ValueError(
            f"Insufficient samples for stratification. Minimum class has "
            f"{min_samples} samples, but need at least {min_required}. "
            f"Class distribution: {class_counts.to_dict()}"
        )

    logger.info(f"Starting stratified splitting for {len(df)} samples")
    logger.info(f"Class distribution: {class_counts.to_dict()}")

    # Step 1: Split into (train+val) and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=config.test_split,
        stratify=y,
        random_state=config.random_seed,
    )

    # Step 2: Split (train+val) into train and val
    # Adjust validation size for the smaller pool
    val_size_adjusted = config.val_split / (config.train_split + config.val_split)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,
        random_state=config.random_seed,
    )

    # Reconstruct DataFrames with labels
    train_df = X_train.copy()
    train_df[config.label_column] = y_train

    val_df = X_val.copy()
    val_df[config.label_column] = y_val

    test_df = X_test.copy()
    test_df[config.label_column] = y_test

    splits = {"train": train_df, "val": val_df, "test": test_df}

    # Log split information
    _log_split_info(splits, config.label_column)

    # Save splits if requested
    if save_splits:
        _save_splits_to_files(splits, config.splits_dir)

    # Return splits if requested
    if return_splits:
        return splits

    return None


def _validate_dataframe(df: pd.DataFrame, config: DataConfig) -> None:
    """Validate input DataFrame has required columns and data."""
    if df.empty:
        raise ValueError("Input DataFrame is empty")

    required_columns = [config.text_column, config.label_column]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {list(df.columns)}"
        )

    # Check for null values in critical columns
    null_counts = df[required_columns].isnull().sum()
    if null_counts.any():
        raise ValueError(
            f"Found null values in required columns: {null_counts[null_counts > 0].to_dict()}"
        )


def _validate_split_ratios(config: DataConfig) -> None:
    """Validate that split ratios are valid."""
    splits = [config.train_split, config.val_split, config.test_split]

    # Check all splits are positive
    if any(split <= 0 for split in splits):
        raise ValueError(f"All split ratios must be positive, got: {splits}")

    # Check splits sum to 1.0 (with floating point tolerance)
    total = sum(splits)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}: {splits}")


def _log_split_info(splits: dict[str, pd.DataFrame], label_column: str) -> None:
    """Log detailed information about the created splits."""
    logger.info("Dataset splits created successfully:")

    for split_name, split_df in splits.items():
        class_dist = split_df[label_column].value_counts().sort_index()
        class_pct = (class_dist / len(split_df) * 100).round(1)

        logger.info(
            f"{split_name.capitalize()}: {len(split_df)} samples - "
            f"Distribution: {dict(zip(class_dist.index, class_pct.values, strict=False))}%"
        )

    # Validate total samples
    total_split_samples = sum(len(split_df) for split_df in splits.values())
    logger.info(f"Total samples across splits: {total_split_samples}")


def _save_splits_to_files(splits: dict[str, pd.DataFrame], splits_dir: str) -> None:
    """Save splits to CSV files in the specified directory."""
    splits_path = Path(splits_dir)
    splits_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving splits to {splits_path}")

    for split_name, split_df in splits.items():
        file_path = splits_path / f"{split_name}.csv"
        split_df.to_csv(file_path, index=False)
        logger.info(f"Saved {split_name} split: {len(split_df)} samples -> {file_path}")

    logger.info("All splits saved successfully")


def validate_splits(
    splits: dict[str, pd.DataFrame],
    original_df: pd.DataFrame,
    label_column: str = "Sentiment",
    text_column: str = "processed_text",
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """
    Validate that splits maintain stratification and data integrity.

    This function performs comprehensive validation of data splits including
    sample count verification, class distribution preservation, and data
    leakage detection.

    Args:
        splits: Dictionary of split DataFrames ('train', 'val', 'test')
        original_df: Original dataset for comparison
        label_column: Name of the label column to validate
        text_column: Name of the text column to check for duplicate content
        tolerance: Maximum allowed deviation in class distribution (0.05 = 5%)

    Returns:
        Dictionary containing validation metrics and status

    Example:
        >>> validation = validate_splits(splits, original_df)
        >>> if validation['is_valid']:
        ...     print("Splits are valid!")
        >>> else:
        ...     print(f"Issues found: {validation['issues']}")
    """
    validation_result = {
        "is_valid": True,
        "issues": [],
        "metrics": {},
        "class_distributions": {},
        "stratification_quality": {},
    }

    try:
        # Validate sample counts
        _validate_sample_counts(splits, original_df, validation_result)

        # Check for data leakage
        _check_data_leakage(splits, validation_result, text_column)

        # Validate class distributions
        _validate_class_distributions(
            splits, original_df, label_column, tolerance, validation_result
        )

        # Check minimum samples per class
        _check_minimum_samples(splits, label_column, validation_result)

        logger.info(f"Validation complete. Valid: {validation_result['is_valid']}")
        if validation_result["issues"]:
            logger.warning(f"Issues found: {validation_result['issues']}")

    except Exception as e:
        validation_result["is_valid"] = False
        validation_result["issues"].append(f"Validation error: {str(e)}")
        logger.error(f"Error during validation: {e}")

    return validation_result


def _validate_sample_counts(
    splits: dict[str, pd.DataFrame],
    original_df: pd.DataFrame,
    validation_result: dict[str, Any],
) -> None:
    """Validate that total sample count matches original dataset."""
    total_split_samples = sum(len(split_df) for split_df in splits.values())
    original_samples = len(original_df)

    if total_split_samples != original_samples:
        validation_result["is_valid"] = False
        validation_result["issues"].append(
            f"Sample count mismatch: {total_split_samples} vs {original_samples}"
        )

    validation_result["metrics"]["total_samples"] = {
        "original": original_samples,
        "splits": total_split_samples,
    }


def _check_data_leakage(
    splits: dict[str, pd.DataFrame],
    validation_result: dict[str, Any],
    text_column: str = "processed_text",
) -> None:
    """
    Check for data leakage between splits by comparing tweet content.

    Args:
        splits: Dictionary of split DataFrames
        validation_result: Dictionary to store validation results
        text_column: Column containing tweet text to check for duplicates
    """
    # Try to find the text column (could be 'processed_text', 'OriginalTweet', or 'text')
    available_text_column = None
    for col_name in [text_column, "OriginalTweet", "text", "processed_text"]:
        if col_name in next(iter(splits.values())).columns:
            available_text_column = col_name
            break

    if not available_text_column:
        # If no text column found, fall back to index-based check (less reliable)
        logger.warning(
            "No text column found for leakage detection, using index-based check"
        )
        all_indices: set[int] = set()
        for split_name, split_df in splits.items():
            split_indices = set(split_df.index)
            overlap = all_indices.intersection(split_indices)
            if overlap:
                validation_result["is_valid"] = False
                validation_result["issues"].append(
                    f"Index overlap detected in {split_name}: {len(overlap)} samples"
                )
            all_indices.update(split_indices)
        return

    # Check for duplicate tweet content across splits
    all_texts: set[str] = set()
    for split_name, split_df in splits.items():
        split_texts = set(split_df[available_text_column].astype(str))
        overlap = all_texts.intersection(split_texts)

        if overlap:
            validation_result["is_valid"] = False
            validation_result["issues"].append(
                f"Data leakage detected in {split_name}: "
                f"{len(overlap)} duplicate tweets found in multiple splits"
            )
            # Log a few examples for debugging
            examples = list(overlap)[:3]
            logger.warning(f"Leakage examples in {split_name}: {examples}")

        all_texts.update(split_texts)


def _validate_class_distributions(
    splits: dict[str, pd.DataFrame],
    original_df: pd.DataFrame,
    label_column: str,
    tolerance: float,
    validation_result: dict[str, Any],
) -> None:
    """Validate class distribution preservation across splits."""
    original_dist = original_df[label_column].value_counts(normalize=True).sort_index()

    for split_name, split_df in splits.items():
        split_dist = split_df[label_column].value_counts(normalize=True).sort_index()

        # Ensure all classes are present
        missing_classes = set(original_dist.index) - set(split_dist.index)
        if missing_classes:
            validation_result["is_valid"] = False
            validation_result["issues"].append(
                f"Missing classes in {split_name}: {missing_classes}"
            )

        # Check distribution preservation within tolerance
        distribution_diff = {}
        max_deviation = 0

        for class_label in original_dist.index:
            original_pct = original_dist.get(class_label, 0)
            split_pct = split_dist.get(class_label, 0)
            deviation = abs(original_pct - split_pct)

            distribution_diff[class_label] = {
                "original": round(original_pct, 4),
                "split": round(split_pct, 4),
                "deviation": round(deviation, 4),
            }

            max_deviation = max(max_deviation, deviation)

        if max_deviation > tolerance:
            validation_result["is_valid"] = False
            validation_result["issues"].append(
                f"Class distribution deviation exceeds tolerance in {split_name}: "
                f"{max_deviation:.3f} > {tolerance}"
            )

        validation_result["class_distributions"][split_name] = distribution_diff
        validation_result["stratification_quality"][split_name] = {
            "max_deviation": round(max_deviation, 4),
            "within_tolerance": max_deviation <= tolerance,
        }


def _check_minimum_samples(
    splits: dict[str, pd.DataFrame],
    label_column: str,
    validation_result: dict[str, Any],
) -> None:
    """Check minimum samples per class in each split."""
    min_samples_threshold = 2  # Minimum for meaningful evaluation
    for split_name, split_df in splits.items():
        class_counts = split_df[label_column].value_counts()
        insufficient_classes = class_counts[class_counts < min_samples_threshold]

        if not insufficient_classes.empty:
            validation_result["is_valid"] = False
            validation_result["issues"].append(
                f"Insufficient samples in {split_name}: "
                f"{insufficient_classes.to_dict()}"
            )


def load_data_splits(
    splits_dir: str | Path,
    split_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Load previously saved data splits from directory.

    This function loads CSV files for each split from the specified directory.
    It validates that all expected files exist and can be loaded successfully.

    Args:
        splits_dir: Directory containing split CSV files
        split_names: List of split names to load (default: ['train', 'val', 'test'])

    Returns:
        Dictionary with loaded DataFrames for each split

    Raises:
        FileNotFoundError: If split directory or required files don't exist
        ValueError: If loaded splits are invalid or empty

    Example:
        >>> splits = load_data_splits("data/splits")
        >>> print(f"Loaded splits: {list(splits.keys())}")
        >>> print(f"Train size: {len(splits['train'])}")
    """
    if split_names is None:
        split_names = ["train", "val", "test"]

    splits_path = Path(splits_dir)

    if not splits_path.exists():
        raise FileNotFoundError(f"Splits directory does not exist: {splits_path}")

    if not splits_path.is_dir():
        raise ValueError(f"Splits path is not a directory: {splits_path}")

    logger.info(f"Loading splits from {splits_path}")

    loaded_splits = {}
    missing_files = []

    for split_name in split_names:
        file_path = splits_path / f"{split_name}.csv"

        if not file_path.exists():
            missing_files.append(str(file_path))
            continue

        try:
            split_df = pd.read_csv(file_path)

            if split_df.empty:
                logger.warning(f"Split file {file_path} is empty")
                continue

            loaded_splits[split_name] = split_df
            logger.info(
                f"Loaded {split_name}: {len(split_df)} samples from {file_path}"
            )

        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            raise ValueError(f"Failed to load split file {file_path}: {e}")

    if missing_files:
        logger.warning(f"Missing split files: {missing_files}")

    if not loaded_splits:
        raise ValueError(f"No valid split files found in {splits_path}")

    logger.info(f"Successfully loaded {len(loaded_splits)} splits")
    return loaded_splits


def save_splits_with_validation(
    splits: dict[str, pd.DataFrame],
    splits_dir: str | Path,
    original_df: pd.DataFrame | None = None,
    label_column: str = "Sentiment",
    force_save: bool = False,
) -> bool:
    """
    Save splits to files with optional validation.

    This function saves splits and optionally validates them before saving.
    It provides atomic operations to prevent partial writes.

    Args:
        splits: Dictionary of split DataFrames to save
        splits_dir: Directory to save split files
        original_df: Original DataFrame for validation (optional)
        label_column: Label column name for validation
        force_save: Whether to save even if validation fails

    Returns:
        True if successfully saved, False otherwise

    Example:
        >>> success = save_splits_with_validation(splits, "data/splits", original_df)
        >>> if success:
        ...     print("Splits saved successfully")
    """
    try:
        # Validate splits if original DataFrame provided
        if original_df is not None:
            validation = validate_splits(splits, original_df, label_column)

            if not validation["is_valid"] and not force_save:
                logger.error(f"Validation failed: {validation['issues']}")
                return False
            elif not validation["is_valid"]:
                logger.warning(
                    f"Saving despite validation issues: {validation['issues']}"
                )

        # Prepare directory
        splits_path = Path(splits_dir)
        splits_path.mkdir(parents=True, exist_ok=True)

        # Use temporary files for atomic operations
        temp_files = {}
        try:
            # Write to temporary files first
            for split_name, split_df in splits.items():
                temp_file = splits_path / f"{split_name}.csv.tmp"
                split_df.to_csv(temp_file, index=False)
                temp_files[split_name] = temp_file

            # Atomically move temporary files to final locations
            for split_name, temp_file in temp_files.items():
                final_file = splits_path / f"{split_name}.csv"
                temp_file.rename(final_file)
                logger.info(
                    f"Saved {split_name}: {len(splits[split_name])} samples -> {final_file}"
                )

            logger.info("All splits saved successfully with validation")
            return True

        except Exception as e:
            # Clean up temporary files on error
            for temp_file in temp_files.values():
                if temp_file.exists():
                    temp_file.unlink()
            raise e

    except Exception as e:
        logger.error(f"Error saving splits: {e}")
        return False


def split_info(
    splits: dict[str, pd.DataFrame],
    label_column: str = "Sentiment",
    show_detailed: bool = True,
) -> None:
    """
    Print detailed information about data splits including class distributions.

    This function provides comprehensive statistics about the splits including
    sample counts, class distributions, and balance metrics.

    Args:
        splits: Dictionary of split DataFrames to analyze
        label_column: Name of the label column to analyze
        show_detailed: Whether to show detailed per-class statistics

    Example:
        >>> split_info(splits, "Sentiment")
        Dataset Split Information:
        ==========================
        Total samples: 5000

        Split sizes:
        - Train: 3500 (70.0%)
        - Val: 750 (15.0%)
        - Test: 750 (15.0%)
        ...
    """
    print("\nDataset Split Information:")
    print("=" * 50)

    # Calculate total samples
    total_samples = sum(len(split_df) for split_df in splits.values())
    print(f"Total samples: {total_samples:,}")

    # Split sizes and percentages
    print("\nSplit sizes:")
    for split_name, split_df in splits.items():
        count = len(split_df)
        percentage = (count / total_samples * 100) if total_samples > 0 else 0
        print(f"- {split_name.capitalize()}: {count:,} ({percentage:.1f}%)")

    if show_detailed and label_column in next(iter(splits.values())).columns:
        # Overall class distribution
        all_labels = pd.concat([df[label_column] for df in splits.values()])
        overall_dist = all_labels.value_counts().sort_index()

        print("\nOverall class distribution:")
        for class_label, count in overall_dist.items():
            percentage = count / len(all_labels) * 100
            print(f"- {class_label}: {count:,} ({percentage:.1f}%)")

        # Per-split class distributions
        print("\nClass distribution by split:")
        print("-" * 80)

        # Create header
        class_labels = sorted(overall_dist.index)
        header = f"{'Split':<8}"
        for label in class_labels:
            header += f"{str(label):<15}"
        print(header)
        print("-" * 80)

        # Print distributions for each split
        for split_name, split_df in splits.items():
            split_dist = split_df[label_column].value_counts().sort_index()
            row = f"{split_name.capitalize():<8}"

            for label in class_labels:
                count = split_dist.get(label, 0)
                split_total = len(split_df)
                percentage = (count / split_total * 100) if split_total > 0 else 0
                row += f"{count} ({percentage:.1f}%)"[:14].ljust(15)

            print(row)

        # Calculate and display stratification quality
        print("\nStratification Quality:")
        print("-" * 30)

        overall_props = overall_dist / len(all_labels)
        max_deviation = 0

        for split_name, split_df in splits.items():
            split_dist = split_df[label_column].value_counts().sort_index()
            split_props = split_dist / len(split_df)

            deviations = []
            for label in class_labels:
                overall_prop = overall_props.get(label, 0)
                split_prop = split_props.get(label, 0)
                deviation = abs(overall_prop - split_prop)
                deviations.append(deviation)
                max_deviation = max(max_deviation, deviation)

            avg_deviation = np.mean(deviations)
            print(
                f"- {split_name.capitalize()}: avg deviation = {avg_deviation:.3f}, max = {max(deviations):.3f}"
            )

        quality_rating = (
            "Excellent"
            if max_deviation < 0.02
            else "Good"
            if max_deviation < 0.05
            else "Fair"
            if max_deviation < 0.10
            else "Poor"
        )
        print(
            f"\nOverall stratification quality: {quality_rating} (max deviation: {max_deviation:.3f})"
        )

        # Memory usage information
        print("\nMemory Usage:")
        print("-" * 20)
        for split_name, split_df in splits.items():
            memory_mb = split_df.memory_usage(deep=True).sum() / 1024 / 1024
            print(f"- {split_name.capitalize()}: {memory_mb:.1f} MB")

        total_memory = (
            sum(df.memory_usage(deep=True).sum() for df in splits.values())
            / 1024
            / 1024
        )
        print(f"- Total: {total_memory:.1f} MB")

    print("=" * 50)


def create_splits_from_config(
    df: pd.DataFrame,
    config: DataConfig | None = None,
    save_splits: bool = True,
    return_splits: bool = True,
    validation_tolerance: float = 0.05,
) -> dict[str, pd.DataFrame] | None:
    """
    Convenience function to create splits using DataConfig with validation.

    This function provides a high-level interface that combines splitting,
    validation, and saving operations using configuration settings.

    Args:
        df: Input DataFrame with preprocessed tweets
        config: DataConfig instance (creates default if None)
        save_splits: Whether to save splits to files
        return_splits: Whether to return splits as DataFrames
        validation_tolerance: Tolerance for class distribution validation

    Returns:
        Dictionary with splits if return_splits=True, otherwise None

    Raises:
        ValueError: If validation fails and splits are invalid

    Example:
        >>> from tweet_classifier.config import DataConfig
        >>> config = DataConfig()
        >>> df = pd.read_csv("data/processed/processed_tweets.csv")
        >>> splits = create_splits_from_config(df, config)
        >>> print("Splits created and validated successfully")
    """
    if config is None:
        logger.info("No config provided, using default DataConfig")
        config = DataConfig()

    logger.info(
        f"Creating splits with ratios: train={config.train_split}, "
        f"val={config.val_split}, test={config.test_split}"
    )

    # Create splits
    splits = create_data_splits(
        df=df,
        config=config,
        save_splits=save_splits,
        return_splits=True,  # Always return for validation
    )

    if splits is None:
        raise ValueError("Failed to create splits")

    # Validate splits
    validation = validate_splits(
        splits=splits,
        original_df=df,
        label_column=config.label_column,
        tolerance=validation_tolerance,
    )

    if not validation["is_valid"]:
        logger.error(f"Split validation failed: {validation['issues']}")
        raise ValueError(f"Invalid splits created: {validation['issues']}")

    logger.info("Splits created and validated successfully")

    # Display information
    split_info(splits, config.label_column, show_detailed=True)

    # Return splits if requested
    if return_splits:
        return splits

    return None


def quick_split(
    df: pd.DataFrame,
    text_column: str = "processed_text",
    label_column: str = "Sentiment",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    show_info: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Quick split function with minimal configuration for rapid prototyping.

    This function provides a simple interface for creating splits without
    requiring a DataConfig instance.

    Args:
        df: Input DataFrame
        text_column: Name of text column
        label_column: Name of label column
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_seed: Random seed for reproducibility
        show_info: Whether to display split information

    Returns:
        Dictionary with train/val/test DataFrames

    Example:
        >>> splits = quick_split(df, "tweet_text", "sentiment")
        >>> print(f"Train: {len(splits['train'])}")
    """
    # Create temporary config
    temp_config = DataConfig(
        train_split=train_ratio,
        val_split=val_ratio,
        test_split=test_ratio,
        text_column=text_column,
        label_column=label_column,
        random_seed=random_seed,
    )

    # Create splits without saving
    splits = create_data_splits(
        df=df,
        config=temp_config,
        save_splits=False,
        return_splits=True,
    )

    if splits is None:
        raise ValueError("Failed to create splits")

    if show_info:
        split_info(splits, label_column, show_detailed=True)

    return splits
