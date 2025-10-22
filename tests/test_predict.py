"""
Unit tests for the prediction/inference script.

This module tests the core functions of the prediction script to ensure
proper model loading, input handling, prediction logic, and output formatting.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import torch

from scripts.predict import (
    create_parser,
    format_detailed_output,
    format_json_output,
    format_simple_output,
    load_model_for_inference,
    predict_batch,
    predict_single,
    read_input_file,
    save_csv_predictions,
)


class TestArgumentParser:
    """Test argument parser functionality."""

    def test_create_parser(self):
        """Test parser creation with all arguments."""
        parser = create_parser()

        # Test with minimal required arguments
        args = parser.parse_args(["--model-path", "test_model"])
        assert args.model_path == "test_model"
        assert args.text is None
        assert args.output_format == "simple"
        assert args.device == "auto"
        assert args.confidence_threshold == 0.0
        assert args.top_k == 1

    def test_parser_with_text_input(self):
        """Test parser with text input."""
        parser = create_parser()
        args = parser.parse_args(["--model-path", "test_model", "--text", "Test tweet"])
        assert args.text == "Test tweet"
        assert args.input_file is None
        assert args.stdin is False
        assert args.interactive is False

    def test_parser_with_file_input(self):
        """Test parser with file input."""
        parser = create_parser()
        args = parser.parse_args(
            ["--model-path", "test_model", "--input-file", "tweets.txt"]
        )
        assert args.input_file == "tweets.txt"
        assert args.text is None

    def test_parser_with_output_options(self):
        """Test parser with output formatting options."""
        parser = create_parser()
        args = parser.parse_args(
            [
                "--model-path",
                "test_model",
                "--text",
                "test",
                "--output-format",
                "json",
                "--output-file",
                "out.json",
            ]
        )
        assert args.output_format == "json"
        assert args.output_file == "out.json"

    def test_parser_with_filtering_options(self):
        """Test parser with filtering options."""
        parser = create_parser()
        args = parser.parse_args(
            [
                "--model-path",
                "test_model",
                "--text",
                "test",
                "--confidence-threshold",
                "0.8",
                "--top-k",
                "3",
            ]
        )
        assert args.confidence_threshold == 0.8
        assert args.top_k == 3


class TestModelLoading:
    """Test model loading functionality."""

    @patch("scripts.predict.AutoTokenizer.from_pretrained")
    @patch("scripts.predict.AutoModelForSequenceClassification.from_pretrained")
    def test_load_model_for_inference_success(
        self, mock_model_class, mock_tokenizer_class
    ):
        """Test successful model loading."""
        # Setup mocks
        mock_model = MagicMock()
        mock_model.config.num_labels = 5
        mock_model.to.return_value = mock_model
        mock_model_class.return_value = mock_model

        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "[PAD]"
        mock_tokenizer_class.return_value = mock_tokenizer

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model"
            model_path.mkdir()

            model, tokenizer, device = load_model_for_inference(str(model_path))

            assert model is not None
            assert tokenizer is not None
            assert device.type in ["cpu", "cuda"]
            mock_model.eval.assert_called_once()

    @patch("scripts.predict.AutoTokenizer.from_pretrained")
    @patch("scripts.predict.AutoModelForSequenceClassification.from_pretrained")
    def test_load_model_with_missing_pad_token(
        self, mock_model_class, mock_tokenizer_class
    ):
        """Test model loading when pad_token is missing."""
        # Setup mocks
        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        mock_model_class.return_value = mock_model

        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = None
        mock_tokenizer.eos_token = "[EOS]"
        mock_tokenizer_class.return_value = mock_tokenizer

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model"
            model_path.mkdir()

            model, tokenizer, device = load_model_for_inference(str(model_path))

            # Check that pad_token was set to eos_token
            assert tokenizer.pad_token == "[EOS]"

    def test_load_model_path_not_found(self):
        """Test error when model path doesn't exist."""
        with pytest.raises(FileNotFoundError, match="Model path not found"):
            load_model_for_inference("/nonexistent/path")

    def test_load_model_path_not_directory(self):
        """Test error when model path is not a directory."""
        with tempfile.NamedTemporaryFile() as tmp_file:
            with pytest.raises(
                FileNotFoundError, match="Model path must be a directory"
            ):
                load_model_for_inference(tmp_file.name)


class TestPredictionLogic:
    """Test prediction functions."""

    def test_predict_single(self):
        """Test single text prediction."""
        # Setup mocks
        mock_model = MagicMock()
        mock_outputs = MagicMock()
        mock_outputs.logits = torch.tensor(
            [[0.1, 0.2, 0.5, 0.15, 0.05]]
        )  # Neutral highest
        mock_model.return_value = mock_outputs

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        mock_preprocessor = MagicMock()
        mock_preprocessor.clean_text.return_value = "cleaned text"

        device = torch.device("cpu")

        # Make prediction
        result = predict_single(
            "Test tweet", mock_model, mock_tokenizer, mock_preprocessor, device
        )

        # Check result structure
        assert "text" in result
        assert "predicted_class" in result
        assert "confidence" in result
        assert "probabilities" in result
        assert len(result["probabilities"]) == 5

        # Check prediction
        assert result["text"] == "Test tweet"
        assert result["processed_text"] == "cleaned text"
        assert result["predicted_class"] == "Neutral"  # Index 2 has highest prob
        assert result["predicted_index"] == 2
        assert 0.2 < result["confidence"] < 0.3  # Should be ~0.26 after softmax

    def test_predict_single_empty_text(self):
        """Test prediction with empty text after preprocessing."""
        # Setup mocks
        mock_model = MagicMock()
        mock_outputs = MagicMock()
        mock_outputs.logits = torch.tensor([[0.2, 0.2, 0.2, 0.2, 0.2]])
        mock_model.return_value = mock_outputs

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        mock_preprocessor = MagicMock()
        mock_preprocessor.clean_text.return_value = ""  # Empty after preprocessing

        device = torch.device("cpu")

        # Make prediction - should handle empty text
        result = predict_single(
            "   ", mock_model, mock_tokenizer, mock_preprocessor, device
        )

        # Check that tokenizer was called with "neutral" fallback
        mock_tokenizer.assert_called_with(
            "neutral",
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        )

    def test_predict_batch(self):
        """Test batch prediction."""
        # Setup mocks
        mock_model = MagicMock()

        # Mock outputs for different batch calls
        first_batch_outputs = MagicMock()
        first_batch_outputs.logits = torch.tensor(
            [
                [0.8, 0.05, 0.05, 0.05, 0.05],  # Extremely Negative
                [0.05, 0.05, 0.05, 0.8, 0.05],  # Positive
            ]
        )

        second_batch_outputs = MagicMock()
        second_batch_outputs.logits = torch.tensor(
            [
                [0.05, 0.05, 0.8, 0.05, 0.05],  # Neutral
            ]
        )

        # Return different outputs for each batch
        mock_model.side_effect = [first_batch_outputs, second_batch_outputs]

        mock_tokenizer = MagicMock()
        mock_tokenizer.side_effect = [
            {
                "input_ids": torch.tensor([[1, 2, 3]] * 2),
                "attention_mask": torch.tensor([[1, 1, 1]] * 2),
            },
            {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            },
        ]

        mock_preprocessor = MagicMock()
        mock_preprocessor.clean_text.side_effect = lambda x: f"cleaned_{x}"

        device = torch.device("cpu")

        # Make batch prediction with batch_size=2
        texts = ["tweet1", "tweet2", "tweet3"]
        results = predict_batch(
            texts, mock_model, mock_tokenizer, mock_preprocessor, device, batch_size=2
        )

        # Check results
        assert len(results) == 3
        assert results[0]["predicted_class"] == "Extremely Negative"
        assert results[1]["predicted_class"] == "Positive"
        assert results[2]["predicted_class"] == "Neutral"

        # Check that preprocessor was called for each text
        assert mock_preprocessor.clean_text.call_count == 3


class TestOutputFormatting:
    """Test output formatting functions."""

    def test_format_simple_output(self):
        """Test simple output formatting."""
        result = {
            "predicted_class": "Positive",
            "confidence": 0.875,
        }
        output = format_simple_output(result)
        assert output == "Positive (confidence: 0.875)"

    def test_format_detailed_output(self):
        """Test detailed output formatting."""
        result = {
            "text": "Test tweet",
            "predicted_class": "Positive",
            "confidence": 0.5,
            "probabilities": {
                "Extremely Negative": 0.1,
                "Negative": 0.15,
                "Neutral": 0.2,
                "Positive": 0.5,
                "Extremely Positive": 0.05,
            },
        }
        output = format_detailed_output(result, top_k=3)

        assert "Test tweet" in output
        assert "Positive (0.500)" in output
        assert "All probabilities:" in output
        # Should show top 3 sorted by probability
        lines = output.split("\n")
        assert any("* Positive" in line for line in lines)  # Marked as top prediction

    def test_format_json_output(self):
        """Test JSON output formatting."""
        result = {
            "text": "Test",
            "processed_text": "test",
            "predicted_class": "Neutral",
            "confidence": 0.6,
            "probabilities": {
                "Extremely Negative": 0.1,
                "Negative": 0.1,
                "Neutral": 0.6,
                "Positive": 0.1,
                "Extremely Positive": 0.1,
            },
        }
        output = format_json_output(result)

        # Parse JSON to verify structure
        parsed = json.loads(output)
        assert parsed["predicted_class"] == "Neutral"
        assert parsed["confidence"] == 0.6
        assert "processed_text" not in parsed  # Should be removed


class TestFileOperations:
    """Test file reading and writing operations."""

    def test_read_input_file_text(self):
        """Test reading from text file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Tweet 1\n")
            f.write("Tweet 2\n")
            f.write("\n")  # Empty line
            f.write("Tweet 3\n")
            file_path = f.name

        try:
            texts = read_input_file(file_path)
            assert len(texts) == 3
            assert texts[0] == "Tweet 1"
            assert texts[1] == "Tweet 2"
            assert texts[2] == "Tweet 3"
        finally:
            Path(file_path).unlink()

    def test_read_input_file_csv(self):
        """Test reading from CSV file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            df = pd.DataFrame(
                {
                    "OriginalTweet": ["Tweet A", "Tweet B", "Tweet C"],
                    "Other": [1, 2, 3],
                }
            )
            df.to_csv(f.name, index=False)
            file_path = f.name

        try:
            texts = read_input_file(file_path)
            assert len(texts) == 3
            assert texts[0] == "Tweet A"
            assert texts[1] == "Tweet B"
            assert texts[2] == "Tweet C"
        finally:
            Path(file_path).unlink()

    def test_read_input_file_not_found(self):
        """Test error when input file doesn't exist."""
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            read_input_file("/nonexistent/file.txt")

    def test_save_csv_predictions(self):
        """Test saving predictions to CSV."""
        results = [
            {
                "text": "Tweet 1",
                "predicted_class": "Positive",
                "confidence": 0.8,
                "probabilities": {
                    "Extremely Negative": 0.05,
                    "Negative": 0.05,
                    "Neutral": 0.05,
                    "Positive": 0.8,
                    "Extremely Positive": 0.05,
                },
            },
            {
                "text": "Tweet 2",
                "predicted_class": "Negative",
                "confidence": 0.7,
                "probabilities": {
                    "Extremely Negative": 0.1,
                    "Negative": 0.7,
                    "Neutral": 0.1,
                    "Positive": 0.05,
                    "Extremely Positive": 0.05,
                },
            },
        ]

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            output_file = f.name

        try:
            save_csv_predictions(results, output_file)

            # Read back and verify
            df = pd.read_csv(output_file)
            assert len(df) == 2
            assert "text" in df.columns
            assert "predicted_class" in df.columns
            assert "confidence" in df.columns
            assert "prob_positive" in df.columns
            assert df.iloc[0]["predicted_class"] == "Positive"
            assert df.iloc[1]["predicted_class"] == "Negative"
        finally:
            Path(output_file).unlink()

    def test_save_csv_predictions_empty(self):
        """Test saving empty results."""
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            output_file = f.name

        try:
            save_csv_predictions([], output_file)
            # Should not create file or create empty file
            assert (
                not Path(output_file).exists() or Path(output_file).stat().st_size == 0
            )
        finally:
            if Path(output_file).exists():
                Path(output_file).unlink()


class TestErrorHandling:
    """Test error handling scenarios."""

    @patch("scripts.predict.AutoModelForSequenceClassification.from_pretrained")
    def test_model_loading_error(self, mock_model_class):
        """Test handling of model loading errors."""
        mock_model_class.side_effect = Exception("Model loading failed")

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model"
            model_path.mkdir()

            with pytest.raises(RuntimeError, match="Failed to load model"):
                load_model_for_inference(str(model_path))

    def test_invalid_csv_format(self):
        """Test handling of malformed CSV that still can be read."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Invalid CSV content\n")
            f.write("Not,proper,csv\nformat")
            file_path = f.name

        try:
            # This CSV can actually be read by pandas, it just has weird headers
            # So it shouldn't raise an error
            texts = read_input_file(file_path)
            assert len(texts) == 2  # Two data rows after header
        finally:
            Path(file_path).unlink()


class TestIntegration:
    """Integration tests with mock components."""

    @patch("scripts.predict.TweetPreprocessor")
    @patch("scripts.predict.load_model_for_inference")
    def test_full_prediction_flow(self, mock_load_model, mock_preprocessor_class):
        """Test complete prediction flow with mocks."""
        # Setup model mock
        mock_model = MagicMock()
        mock_outputs = MagicMock()
        mock_outputs.logits = torch.tensor([[0.1, 0.1, 0.6, 0.1, 0.1]])
        mock_model.return_value = mock_outputs

        # Setup tokenizer mock
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        # Setup preprocessor mock
        mock_preprocessor = MagicMock()
        mock_preprocessor.clean_text.return_value = "cleaned text"
        mock_preprocessor_class.return_value = mock_preprocessor

        # Setup load_model return
        device = torch.device("cpu")
        mock_load_model.return_value = (mock_model, mock_tokenizer, device)

        # Import and call main prediction function
        from scripts.predict import predict_single

        # Use the actual function with mocked components
        result = predict_single(
            "Test tweet", mock_model, mock_tokenizer, mock_preprocessor, device
        )

        # Verify result
        assert result["predicted_class"] == "Neutral"
        assert 0.25 < result["confidence"] < 0.35  # After softmax ~0.29
        assert len(result["probabilities"]) == 5
