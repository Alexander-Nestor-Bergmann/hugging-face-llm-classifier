"""
Shared constants for the tweet sentiment classifier.

This module contains all shared constants used across the tweet classifier
components, ensuring consistency and avoiding duplication.
"""

from enum import IntEnum


# 5-class sentiment classification labels
class SentimentLabel(IntEnum):
    """Enumeration for 5-class sentiment labels."""

    EXTREMELY_NEGATIVE = 0
    NEGATIVE = 1
    NEUTRAL = 2
    POSITIVE = 3
    EXTREMELY_POSITIVE = 4


# Mapping from label IDs to human-readable names
SENTIMENT_LABELS: dict[int, str] = {
    SentimentLabel.EXTREMELY_NEGATIVE: "Extremely Negative",
    SentimentLabel.NEGATIVE: "Negative",
    SentimentLabel.NEUTRAL: "Neutral",
    SentimentLabel.POSITIVE: "Positive",
    SentimentLabel.EXTREMELY_POSITIVE: "Extremely Positive",
}

# Reverse mapping from names to IDs
LABEL_TO_ID: dict[str, int] = {v: k for k, v in SENTIMENT_LABELS.items()}

# Short label names for visualization
SENTIMENT_LABELS_SHORT: dict[int, str] = {
    SentimentLabel.EXTREMELY_NEGATIVE: "Ex. Neg",
    SentimentLabel.NEGATIVE: "Neg",
    SentimentLabel.NEUTRAL: "Neutral",
    SentimentLabel.POSITIVE: "Pos",
    SentimentLabel.EXTREMELY_POSITIVE: "Ex. Pos",
}

# Number of sentiment classes
NUM_SENTIMENT_CLASSES = len(SENTIMENT_LABELS)
