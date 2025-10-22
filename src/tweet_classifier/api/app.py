"""
FastAPI application for tweet sentiment classification.

This module provides a RESTful API for serving the fine-tuned tweet sentiment
classifier. It includes endpoints for prediction, health checking, and model
information, with proper validation, error handling, and documentation.

Usage:
    uvicorn src.tweet_classifier.api.app:app --reload
    curl -X POST http://localhost:8000/predict \\
        -H "Content-Type: application/json" \\
        -d '{"text": "Great vaccine news!"}'
"""

import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from tweet_classifier.constants import SENTIMENT_LABELS
from tweet_classifier.data.preprocessing import TweetPreprocessor

logger = logging.getLogger(__name__)


# Configuration
@dataclass
class APIConfig:
    """Configuration for FastAPI application."""

    host: str = "0.0.0.0"
    port: int = 8000
    model_path: str = "models/best_model"
    max_text_length: int = 280
    enable_cors: bool = True
    debug: bool = False
    cors_origins: list[str] | None = None

    def __post_init__(self) -> None:
        """Initialize configuration with defaults."""
        if self.cors_origins is None:
            self.cors_origins = ["*"] if self.debug else []


# Global state for model management
class ModelManager:
    """Singleton for managing model instance across requests."""

    _instance = None
    _model = None
    _tokenizer = None
    _preprocessor = None
    _device = None
    _model_path = None
    _startup_time = None

    def __new__(cls) -> "ModelManager":
        """Singleton pattern implementation."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    @property
    def model_path(self) -> str | None:
        """Get current model path."""
        return self._model_path

    @property
    def uptime_seconds(self) -> float:
        """Get uptime in seconds."""
        if self._startup_time is None:
            return 0.0
        return (datetime.now(timezone.utc) - self._startup_time).total_seconds()

    def load_model(self, model_path: str, device: str = "auto") -> None:
        """Load model and tokenizer for inference.

        Args:
            model_path: Path to saved model directory
            device: Device selection (auto/cpu/cuda)

        Raises:
            RuntimeError: If model loading fails
        """
        model_path_obj = Path(model_path)

        # Validate model path
        if not model_path_obj.exists():
            raise RuntimeError(f"Model path not found: {model_path}")

        if not model_path_obj.is_dir():
            raise RuntimeError(f"Model path must be a directory: {model_path}")

        logger.info(f"Loading model from {model_path}")

        try:
            # Load model and tokenizer
            self._model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path_obj)
            )
            self._tokenizer = AutoTokenizer.from_pretrained(str(model_path_obj))

            # Handle missing pad token
            if self._tokenizer.pad_token is None:
                logger.warning("Tokenizer pad_token not set, using eos_token")
                self._tokenizer.pad_token = self._tokenizer.eos_token

            # Determine device
            if device == "auto":
                self._device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
            elif device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available, using CPU")
                self._device = torch.device("cpu")
            else:
                self._device = torch.device(device)

            logger.info(f"Using device: {self._device}")

            # Move model to device and set to evaluation mode
            self._model = self._model.to(self._device)
            self._model.eval()

            # Initialize preprocessor
            self._preprocessor = TweetPreprocessor()

            # Store model path and startup time
            self._model_path = str(model_path_obj)
            self._startup_time = datetime.now(timezone.utc)

            # Validate model configuration
            if (
                hasattr(self._model.config, "num_labels")
                and self._model.config.num_labels != 5
            ):
                logger.warning(
                    f"Model has {self._model.config.num_labels} labels, "
                    f"expected 5 for sentiment classification"
                )

            logger.info("Model loaded successfully")

        except Exception as e:
            self._model = None
            self._tokenizer = None
            self._preprocessor = None
            self._device = None
            self._model_path = None
            self._startup_time = None
            raise RuntimeError(f"Failed to load model: {e}") from e

    def predict(self, text: str, max_length: int = 128) -> dict[str, Any]:
        """Make prediction for a single tweet.

        Args:
            text: Tweet text to predict
            max_length: Maximum sequence length

        Returns:
            Dictionary with prediction results

        Raises:
            RuntimeError: If model is not loaded or prediction fails
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        try:
            # Preprocess text
            assert self._preprocessor is not None
            processed_text = self._preprocessor.clean_text(text)

            # Handle empty text
            if not processed_text or processed_text.isspace():
                logger.warning("Empty text after preprocessing")
                processed_text = "neutral"

            # Tokenize
            assert self._tokenizer is not None
            inputs = self._tokenizer(
                processed_text,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )

            # Move to device
            inputs = {key: val.to(self._device) for key, val in inputs.items()}

            # Make prediction
            start_time = time.time()
            with torch.no_grad():
                assert self._model is not None
                outputs = self._model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
            processing_time = (time.time() - start_time) * 1000  # ms

            # Convert to numpy
            probs = probabilities.cpu().numpy()[0]

            # Get predicted class
            predicted_idx = int(probs.argmax())
            confidence = float(probs[predicted_idx])

            # Create result dictionary
            result = {
                "text": text,
                "predicted_class": SENTIMENT_LABELS[predicted_idx],
                "predicted_index": predicted_idx,
                "confidence": confidence,
                "probabilities": {
                    SENTIMENT_LABELS[i]: float(probs[i]) for i in range(5)
                },
                "processing_time_ms": round(processing_time, 2),
            }

            return result

        except Exception as e:
            raise RuntimeError(f"Prediction failed: {e}") from e


# Global model manager instance
model_manager = ModelManager()


# Pydantic models for request/response validation
class PredictRequest(BaseModel):
    """Request model for prediction endpoint."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=280,
        description="Tweet text to classify (1-280 characters)",
        examples=["This vaccine news is amazing!"],
    )
    return_probabilities: bool = Field(
        default=True,
        description="Whether to return probability scores for all classes",
    )
    confidence_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold (0.0-1.0)",
    )


class PredictResponse(BaseModel):
    """Response model for prediction endpoint."""

    text: str = Field(..., description="Original input text")
    predicted_class: str = Field(..., description="Predicted sentiment class")
    predicted_index: int = Field(..., description="Predicted class index (0-4)")
    confidence: float = Field(..., description="Confidence score for prediction")
    probabilities: dict[str, float] | None = Field(
        default=None, description="Probability scores for all classes"
    )
    processing_time_ms: float = Field(
        ..., description="Processing time in milliseconds"
    )


class HealthResponse(BaseModel):
    """Response model for health endpoint."""

    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_path: str | None = Field(default=None, description="Path to loaded model")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")
    timestamp: str = Field(..., description="Current timestamp")


class InfoResponse(BaseModel):
    """Response model for info endpoint."""

    model_name: str = Field(..., description="Base model name")
    num_classes: int = Field(..., description="Number of classification classes")
    class_labels: list[str] = Field(..., description="Class label names")
    max_text_length: int = Field(..., description="Maximum text length")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Response model for errors."""

    detail: str = Field(..., description="Error message")
    error_type: str | None = Field(default=None, description="Error type")


# Application lifecycle management
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application lifecycle (startup/shutdown)."""
    # Startup
    logger.info("Starting up FastAPI application")
    try:
        # Load configuration from environment or defaults
        config = APIConfig()
        app.state.config = config

        # Load model
        model_manager.load_model(config.model_path)
        logger.info("Application startup completed")
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down FastAPI application")


# Create FastAPI application
def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="Tweet Sentiment Classifier API",
        description=(
            "REST API for classifying tweet sentiment using a fine-tuned "
            "transformer model. Supports 5-class classification: "
            "Extremely Negative, Negative, Neutral, Positive, Extremely Positive."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Add CORS middleware with config-based origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,  # Use config value, not hardcoded
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # Exception handlers
    @app.exception_handler(ValidationError)
    async def validation_exception_handler(
        request: Request, exc: ValidationError
    ) -> JSONResponse:
        """Handle Pydantic validation errors."""
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": "validation_error"},
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        """Handle HTTP exceptions."""
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_type": "http_error"},
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """Handle general exceptions."""
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "error_type": "internal_error",
            },
        )

    return app


# Create app instance
app = create_app()


# API Endpoints
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Check service health and model status."""
    return HealthResponse(
        status="healthy" if model_manager.is_loaded else "unhealthy",
        model_loaded=model_manager.is_loaded,
        model_path=model_manager.model_path,
        uptime_seconds=model_manager.uptime_seconds,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/info", response_model=InfoResponse, tags=["Information"])
async def get_info() -> InfoResponse:
    """Get model and API information."""
    return InfoResponse(
        model_name="distilbert-base-uncased",
        num_classes=5,
        class_labels=list(SENTIMENT_LABELS.values()),
        max_text_length=280,
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict_sentiment(request: PredictRequest) -> PredictResponse:
    """Predict sentiment for a tweet.

    Classifies the input tweet into one of 5 sentiment categories:
    - Extremely Negative (0)
    - Negative (1)
    - Neutral (2)
    - Positive (3)
    - Extremely Positive (4)

    Returns the predicted class, confidence score, and optionally
    probability scores for all classes.
    """
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=503, detail="Model not loaded, service unavailable"
        )

    try:
        # Make prediction
        result = model_manager.predict(request.text)

        # Check confidence threshold
        if result["confidence"] < request.confidence_threshold:
            logger.warning(
                f"Prediction confidence {result['confidence']:.3f} "
                f"below threshold {request.confidence_threshold:.3f}"
            )

        # Create response
        response = PredictResponse(
            text=result["text"],
            predicted_class=result["predicted_class"],
            predicted_index=result["predicted_index"],
            confidence=result["confidence"],
            processing_time_ms=result["processing_time_ms"],
        )

        # Include probabilities if requested
        if request.return_probabilities:
            response.probabilities = result["probabilities"]

        return response

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {str(e)}"
        ) from e


# Root endpoint
@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    """Root endpoint with API information."""
    return {
        "message": "Tweet Sentiment Classifier API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "info": "/info",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
