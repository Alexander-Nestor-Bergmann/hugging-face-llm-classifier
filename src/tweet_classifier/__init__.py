"""
Tweet Classifier: Fine-tuned transformer model for coronavirus tweet sentiment classification.

This package provides a modular framework for training and deploying transformer models
for 5-class sentiment analysis of tweets.
"""

from .config import DataConfig, ModelConfig, TrainingConfig, load_config_from_env

__version__ = "0.1.0"
__all__ = ["DataConfig", "ModelConfig", "TrainingConfig", "load_config_from_env"]
