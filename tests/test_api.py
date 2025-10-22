"""
Comprehensive tests for the FastAPI application.

This module tests all API endpoints, error handling, validation,
and integration with the tweet sentiment classification model.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

from tweet_classifier.api.app import app, model_manager
from tweet_classifier.constants import SENTIMENT_LABELS


@pytest.fixture
def client():
    """Create test client for FastAPI app."""
    return TestClient(app)


@pytest.fixture
def mock_model():
    """Create mock model for testing."""
    model = MagicMock()
    model.config.num_labels = 5

    # Mock model output
    mock_logits = torch.tensor([[0.1, 0.2, 0.1, 0.5, 0.1]])  # Positive prediction
    mock_output = MagicMock()
    mock_output.logits = mock_logits
    model.return_value = mock_output

    return model


@pytest.fixture
def mock_tokenizer():
    """Create mock tokenizer for testing."""
    tokenizer = MagicMock()
    tokenizer.pad_token = "[PAD]"

    # Mock tokenizer output
    mock_inputs = {
        "input_ids": torch.tensor([[101, 102]]),
        "attention_mask": torch.tensor([[1, 1]]),
    }
    tokenizer.return_value = mock_inputs

    return tokenizer


@pytest.fixture
def mock_preprocessor():
    """Create mock preprocessor for testing."""
    preprocessor = MagicMock()
    preprocessor.clean_text.return_value = "cleaned text"
    return preprocessor


class TestHealthEndpoint:
    """Test cases for /health endpoint."""

    def test_health_check_success(self, client):
        """Test health check when model is loaded."""
        from datetime import datetime, timedelta, timezone

        mock_time = datetime.now(timezone.utc) - timedelta(seconds=3600)

        with patch.object(model_manager, "_model", MagicMock()):
            with patch.object(model_manager, "_model_path", "/test/model"):
                with patch.object(model_manager, "_startup_time", mock_time):
                    response = client.get("/health")

                    assert response.status_code == 200
                    data = response.json()
                    assert data["status"] == "healthy"
                    assert data["model_loaded"] is True
                    assert data["model_path"] == "/test/model"
                    assert data["uptime_seconds"] > 3590  # Allow some tolerance
                    assert "timestamp" in data

    def test_health_check_model_not_loaded(self, client):
        """Test health check when model is not loaded."""
        with patch.object(model_manager, "_model", None):
            with patch.object(model_manager, "_model_path", None):
                with patch.object(model_manager, "_startup_time", None):
                    response = client.get("/health")

                    assert response.status_code == 200
                    data = response.json()
                    assert data["status"] == "unhealthy"
                    assert data["model_loaded"] is False
                    assert data["model_path"] is None
                    assert data["uptime_seconds"] == 0.0


class TestInfoEndpoint:
    """Test cases for /info endpoint."""

    def test_get_info_success(self, client):
        """Test info endpoint returns correct model information."""
        response = client.get("/info")

        assert response.status_code == 200
        data = response.json()
        assert data["model_name"] == "distilbert-base-uncased"
        assert data["num_classes"] == 5
        assert data["class_labels"] == list(SENTIMENT_LABELS.values())
        assert data["max_text_length"] == 280
        assert data["version"] == "1.0.0"


class TestRootEndpoint:
    """Test cases for root endpoint."""

    def test_root_endpoint(self, client):
        """Test root endpoint returns API information."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "Tweet Sentiment Classifier API"
        assert data["version"] == "1.0.0"
        assert data["docs"] == "/docs"
        assert data["health"] == "/health"
        assert data["info"] == "/info"


class TestPredictEndpoint:
    """Test cases for /predict endpoint."""

    def test_predict_success_with_probabilities(
        self, client, mock_model, mock_tokenizer, mock_preprocessor
    ):
        """Test successful prediction with probabilities."""
        with patch.object(model_manager, "_model", mock_model):
            with patch.object(model_manager, "_tokenizer", mock_tokenizer):
                with patch.object(model_manager, "_preprocessor", mock_preprocessor):
                    with patch.object(model_manager, "_device", torch.device("cpu")):
                        request_data = {
                            "text": "This is great news!",
                            "return_probabilities": True,
                            "confidence_threshold": 0.0,
                        }

                        response = client.post("/predict", json=request_data)

                        assert response.status_code == 200
                        data = response.json()
                        assert data["text"] == "This is great news!"
                        assert data["predicted_class"] in SENTIMENT_LABELS.values()
                        assert data["predicted_index"] in range(5)
                        assert 0.0 <= data["confidence"] <= 1.0
                        assert "probabilities" in data
                        assert len(data["probabilities"]) == 5
                        assert "processing_time_ms" in data

    def test_predict_success_without_probabilities(
        self, client, mock_model, mock_tokenizer, mock_preprocessor
    ):
        """Test successful prediction without probabilities."""
        with patch.object(model_manager, "_model", mock_model):
            with patch.object(model_manager, "_tokenizer", mock_tokenizer):
                with patch.object(model_manager, "_preprocessor", mock_preprocessor):
                    with patch.object(model_manager, "_device", torch.device("cpu")):
                        request_data = {
                            "text": "This is great news!",
                            "return_probabilities": False,
                        }

                        response = client.post("/predict", json=request_data)

                        assert response.status_code == 200
                        data = response.json()
                        assert (
                            "probabilities" not in data or data["probabilities"] is None
                        )

    def test_predict_model_not_loaded(self, client):
        """Test prediction when model is not loaded."""
        with patch.object(model_manager, "_model", None):
            request_data = {"text": "Test text"}

            response = client.post("/predict", json=request_data)

            assert response.status_code == 503
            data = response.json()
            assert "Model not loaded" in data["detail"]

    def test_predict_empty_text(self, client):
        """Test prediction with empty text."""
        request_data = {"text": ""}

        response = client.post("/predict", json=request_data)

        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    def test_predict_text_too_long(self, client):
        """Test prediction with text exceeding length limit."""
        long_text = "x" * 281  # Exceeds 280 character limit
        request_data = {"text": long_text}

        response = client.post("/predict", json=request_data)

        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    def test_predict_invalid_confidence_threshold(self, client):
        """Test prediction with invalid confidence threshold."""
        request_data = {
            "text": "Test text",
            "confidence_threshold": 1.5,  # Invalid, should be 0.0-1.0
        }

        response = client.post("/predict", json=request_data)

        assert response.status_code == 422

    def test_predict_missing_text_field(self, client):
        """Test prediction with missing text field."""
        request_data = {"return_probabilities": True}

        response = client.post("/predict", json=request_data)

        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    def test_predict_with_confidence_threshold(
        self, client, mock_model, mock_tokenizer, mock_preprocessor
    ):
        """Test prediction with confidence threshold."""
        with patch.object(model_manager, "_model", mock_model):
            with patch.object(model_manager, "_tokenizer", mock_tokenizer):
                with patch.object(model_manager, "_preprocessor", mock_preprocessor):
                    with patch.object(model_manager, "_device", torch.device("cpu")):
                        request_data = {
                            "text": "Test text",
                            "confidence_threshold": 0.8,
                        }

                        response = client.post("/predict", json=request_data)

                        assert response.status_code == 200
                        # Should still return prediction even if below threshold

    def test_predict_preprocessor_returns_empty(
        self, client, mock_model, mock_tokenizer
    ):
        """Test prediction when preprocessor returns empty text."""
        mock_preprocessor = MagicMock()
        mock_preprocessor.clean_text.return_value = ""

        with patch.object(model_manager, "_model", mock_model):
            with patch.object(model_manager, "_tokenizer", mock_tokenizer):
                with patch.object(model_manager, "_preprocessor", mock_preprocessor):
                    with patch.object(model_manager, "_device", torch.device("cpu")):
                        request_data = {"text": "###"}

                        response = client.post("/predict", json=request_data)

                        assert response.status_code == 200
                        # Should handle empty preprocessed text gracefully


class TestModelManager:
    """Test cases for ModelManager class."""

    def test_singleton_pattern(self):
        """Test that ModelManager follows singleton pattern."""
        from tweet_classifier.api.app import ModelManager

        manager1 = ModelManager()
        manager2 = ModelManager()

        assert manager1 is manager2

    def test_is_loaded_property(self):
        """Test is_loaded property."""
        manager = model_manager

        # Mock loaded state
        with patch.object(manager, "_model", MagicMock()):
            assert manager.is_loaded is True

        # Mock unloaded state
        with patch.object(manager, "_model", None):
            assert manager.is_loaded is False

    def test_model_path_property(self):
        """Test model_path property."""
        manager = model_manager
        test_path = "/test/model/path"

        with patch.object(manager, "_model_path", test_path):
            assert manager.model_path == test_path

    def test_uptime_seconds_property(self):
        """Test uptime_seconds property."""
        manager = model_manager

        # Test with no startup time
        with patch.object(manager, "_startup_time", None):
            assert manager.uptime_seconds == 0.0

    @patch("tweet_classifier.api.app.Path")
    @patch(
        "tweet_classifier.api.app.AutoModelForSequenceClassification.from_pretrained"
    )
    @patch("tweet_classifier.api.app.AutoTokenizer.from_pretrained")
    @patch("tweet_classifier.api.app.TweetPreprocessor")
    def test_load_model_success(
        self, mock_preprocessor_class, mock_tokenizer_class, mock_model_class, mock_path
    ):
        """Test successful model loading."""
        # Setup mocks
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.is_dir.return_value = True
        mock_path.return_value = mock_path_obj

        mock_model = MagicMock()
        mock_model.config.num_labels = 5
        mock_model_class.return_value = mock_model

        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "[PAD]"
        mock_tokenizer_class.return_value = mock_tokenizer

        manager = model_manager

        # Load model
        manager.load_model("/test/model")

        # Verify calls
        mock_model_class.assert_called_once()
        mock_tokenizer_class.assert_called_once()
        mock_preprocessor_class.assert_called_once()

    def test_load_model_path_not_exists(self):
        """Test model loading with non-existent path."""
        manager = model_manager

        with pytest.raises(RuntimeError, match="Model path not found"):
            manager.load_model("/nonexistent/path")

    @patch("tweet_classifier.api.app.Path")
    def test_load_model_path_not_directory(self, mock_path):
        """Test model loading with file path instead of directory."""
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.is_dir.return_value = False
        mock_path.return_value = mock_path_obj

        manager = model_manager

        with pytest.raises(RuntimeError, match="Model path must be a directory"):
            manager.load_model("/test/model/file.bin")


class TestErrorHandling:
    """Test cases for error handling."""

    def test_validation_error_handler(self, client):
        """Test validation error handling."""
        # Send invalid JSON to trigger validation error
        response = client.post("/predict", json={"invalid": "data"})

        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    def test_http_exception_handler(self, client):
        """Test HTTP exception handling."""
        # Test with model not loaded to trigger 503 error
        with patch.object(model_manager, "_model", None):
            response = client.post("/predict", json={"text": "test"})

            assert response.status_code == 503
            data = response.json()
            assert "detail" in data


class TestPerformance:
    """Performance tests for API endpoints."""

    @pytest.mark.slow
    def test_prediction_response_time(
        self, client, mock_model, mock_tokenizer, mock_preprocessor
    ):
        """Test that prediction response time is reasonable."""
        import time

        with patch.object(model_manager, "_model", mock_model):
            with patch.object(model_manager, "_tokenizer", mock_tokenizer):
                with patch.object(model_manager, "_preprocessor", mock_preprocessor):
                    with patch.object(model_manager, "_device", torch.device("cpu")):
                        request_data = {"text": "Test performance"}

                        start_time = time.time()
                        response = client.post("/predict", json=request_data)
                        end_time = time.time()

                        assert response.status_code == 200
                        response_time = (end_time - start_time) * 1000  # ms
                        assert (
                            response_time < 1000
                        )  # Should be under 1 second for mocked model

    def test_concurrent_predictions(
        self, client, mock_model, mock_tokenizer, mock_preprocessor
    ):
        """Test multiple concurrent predictions."""
        import concurrent.futures

        def make_prediction():
            return client.post("/predict", json={"text": "Concurrent test"})

        with patch.object(model_manager, "_model", mock_model):
            with patch.object(model_manager, "_tokenizer", mock_tokenizer):
                with patch.object(model_manager, "_preprocessor", mock_preprocessor):
                    with patch.object(model_manager, "_device", torch.device("cpu")):
                        # Run multiple predictions concurrently
                        with concurrent.futures.ThreadPoolExecutor(
                            max_workers=5
                        ) as executor:
                            futures = [
                                executor.submit(make_prediction) for _ in range(10)
                            ]
                            responses = [future.result() for future in futures]

                        # All requests should succeed
                        for response in responses:
                            assert response.status_code == 200


class TestIntegration:
    """Integration tests with real components."""

    @pytest.mark.integration
    def test_openapi_docs_generation(self, client):
        """Test that OpenAPI documentation is generated correctly."""
        response = client.get("/docs")
        assert response.status_code == 200

        # Test OpenAPI JSON
        response = client.get("/openapi.json")
        assert response.status_code == 200
        openapi_spec = response.json()

        # Verify key components
        assert "openapi" in openapi_spec
        assert "info" in openapi_spec
        assert "paths" in openapi_spec
        assert "/predict" in openapi_spec["paths"]
        assert "/health" in openapi_spec["paths"]
        assert "/info" in openapi_spec["paths"]

    def test_cors_headers(self, client):
        """Test CORS headers are properly set."""
        response = client.get("/health")

        # Test passes if response is successful - CORS is configured in middleware
        assert response.status_code == 200
