# 🐦 Fine-tuned Coronavirus Tweet Classifier

[![Python](https://img.shields.io/badge/python-v3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow)](https://huggingface.co/docs/transformers)
[![Package Manager](https://img.shields.io/badge/Package%20Manager-UV-blue.svg)](https://github.com/astral-sh/uv)

**A production-ready framework for fine-tuning HuggingFace transformer models (LLMs) on text classification tasks. Demonstrates end-to-end training pipeline with COVID-19 tweet sentiment analysis achieving 85.78% F1 score.**

## 📊 Model Performance

**Production Model: 85.78% Weighted F1** | Training Time: 3 minutes | Dataset: 44,955 COVID-19 tweets

<table>
<tr>
<td width="50%">

### Overall Metrics
| Metric | Score |
|--------|-------|
| Weighted F1 | **85.78%** |
| Macro F1 | 86.13% |
| Accuracy | 85.80% |
| MCC | 81.99% |

</td>
<td width="50%">

### Per-Class F1 Scores
| Sentiment | F1 |
|-----------|-----|
| Extremely Negative | 86.89% |
| Negative | 83.95% |
| Neutral | 87.77% |
| Positive | 84.48% |
| Extremely Positive | 87.56% |

</td>
</tr>
</table>

<p align="center">
  <img src="docs/images/overall_performance.png" width="48%" />
  <img src="docs/images/per_class_performance.png" width="48%" />
</p>

<p align="center">
  <img src="docs/images/hugging-face-metrics.png" width="100%" />
</p>

**Training Configuration:** DistilBERT-base-uncased (66M params) • 5 epochs • Batch size 32 • Learning rate 3e-5 • Mixed precision (FP16)

---

## 🎯 Overview

This is a **comprehensive framework for fine-tuning large language models (LLMs) from HuggingFace** on custom text classification tasks. The project showcases the complete ML pipeline—from data preprocessing to production deployment—using COVID-19 tweet sentiment analysis as a demonstration.

The framework classifies text into five granular sentiment categories:

- **Extremely Negative** - Highly negative sentiment expressing severe distress or anger
- **Negative** - Generally negative sentiment or mild dissatisfaction  
- **Neutral** - Objective or balanced sentiment without strong opinion
- **Positive** - Generally positive sentiment or mild satisfaction
- **Extremely Positive** - Highly positive sentiment expressing joy or enthusiasm

### What Makes This Framework Useful

| Component | Description |
|-----------|-------------|
| **🤗 HuggingFace Integration** | Fine-tune any transformer model (BERT, RoBERTa, DistilBERT, etc.) |
| **🔧 Production Architecture** | Modular design with SOLID principles, 172 test cases |
| **🚀 Performance Optimized** | Mixed precision training, gradient accumulation, early stopping |
| **📊 Experiment Tracking** | Full WandB integration with metrics, artifacts, and model versioning |
| **⚙️ Flexible Configuration** | YAML-based configs for rapid experimentation |
| **📦 Ready to Deploy** | Complete training → evaluation → inference pipeline |
---

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Configuration](#-configuration)
- [Architecture](#-architecture)
- [Development](#-development)
- [Documentation](#-documentation)

---

## 🚀 Quick Start

```bash
# 1. Install
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv && uv sync

# 2. Configure (optional)
cp .env.example .env
# Add your WANDB_API_KEY to .env

# 3. Train
uv run python scripts/train.py --config configs/production_run.yaml

# 4. Predict  
uv run python scripts/predict.py \
  --model-path models/production_model \
  --text "Great news about the vaccine rollout!"
```

**Output:** `Extremely Positive (confidence: 0.94)`

[📚 Full Installation Guide →](docs/INSTALLATION.md)

---

## 💻 Usage

### Training

```bash
# Production training (5 epochs, ~3 mins)
uv run python scripts/train.py --config configs/production_run.yaml

# Quick test run (1 epoch)  
uv run python scripts/train.py --config configs/fast_dev_run.yaml

# Custom configuration
uv run python scripts/train.py \
  --config configs/base_config.yaml \
  --output-dir models/my_experiment \
  --seed 42
```

### Evaluation

```bash
# Evaluate on test set
uv run python scripts/evaluate.py \
  --model-path models/production_model \
  --test-data data/splits/test.csv \
  --output-dir results/ \
  --generate-plots
```

### Prediction

```bash
# Single tweet
uv run python scripts/predict.py \
  --model-path models/production_model \
  --text "Worried about the new variant"

# Batch prediction from file
uv run python scripts/predict.py \
  --model-path models/production_model \
  --input-file tweets.txt \
  --output-format csv \
  --output-file predictions.csv

# Interactive mode
uv run python scripts/predict.py \
  --model-path models/production_model \
  --interactive
```


---

## 📁 Project Structure

```
├── configs/               # Training configurations
│   ├── production_run.yaml   # Production settings (85.78% F1)
│   ├── base_config.yaml      # Standard training
│   └── fast_dev_run.yaml     # Quick testing
├── data/
│   ├── raw/                  # Raw COVID-19 tweets (44,955 samples)
│   ├── processed/            # Preprocessed data
│   └── splits/               # Train/val/test splits
├── models/                   # Trained models and checkpoints
├── scripts/
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation script
│   └── predict.py            # Prediction script
├── src/tweet_classifier/
│   ├── data/                 # Data processing pipeline
│   ├── models/               # Model and metrics
│   ├── training/             # Training orchestration
│   └── api/                  # FastAPI endpoint (optional)
└── tests/                    # 172 test cases
```

---

## ⚙️ Configuration

Training behavior is controlled via YAML configs:

```yaml
# configs/production_run.yaml (excerpt)
training:
  num_epochs: 5
  learning_rate: 0.00003  # 3e-5
  per_device_train_batch_size: 32
  fp16: true
  metric_for_best_model: "eval_f1_weighted"
  early_stopping_patience: 5
```

**Environment Variables** (`.env`):
- `WANDB_API_KEY` - W&B tracking (optional)
- `WANDB_PROJECT` - Project name (default: from config)
- `WANDB_ENTITY` - Your W&B username

---

## 🏗️ Architecture

The system follows a modular, layered architecture with clear separation of concerns:

```
┌─────────────────────────────────────────────────┐
│        CLI Scripts & API (User Interface)        │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│     Training & Inference (Business Logic)       │
│   TweetTrainer • TweetClassifier • Metrics      │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│         Data Layer (Preprocessing)              │
│  TweetPreprocessor • TweetDataset • Splitter    │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│     Foundation (HuggingFace Transformers)       │
└─────────────────────────────────────────────────┘
```

**Key Components:**
- **Data Pipeline**: Tweet preprocessing → tokenization → PyTorch Dataset
- **Model**: DistilBERT-base-uncased (66M params) with 5-class head
- **Training**: Custom trainer with WandB callbacks, early stopping, checkpointing
- **Evaluation**: Comprehensive metrics (F1, precision, recall, confusion matrix)

---

## 🧪 Development

### Running Tests

```bash
# All tests (172 cases)
uv run pytest tests/ -v

# With coverage
uv run pytest tests/ --cov=src/tweet_classifier --cov-report=html

# Fast tests only
uv run pytest tests/ -m "not slow"
```

### Code Quality

```bash
# Format code
uv run ruff format src/ scripts/ tests/

# Lint
uv run ruff check src/ scripts/ tests/ --fix

# Type check
uv run mypy src/
```

### Contributing

1. Fork and clone the repository
2. Create a feature branch
3. Write tests for new functionality
4. Ensure tests pass and code is formatted
5. Submit pull request

---

## 📊 Dataset

This project uses the **COVID-19 NLP Text Classification** dataset:

- **Source**: [Kaggle Dataset](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification)
- **Size**: 44,955 labeled tweets
- **Classes**: 5 sentiment categories (Extremely Negative → Extremely Positive)
- **Balance**: ~2:1 ratio between most/least frequent classes

**Citation:**
```bibtex
@dataset{covid19_nlp_2020,
  title={COVID-19 NLP Text Classification},
  author={DataTattle},
  year={2020},
  url={https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification}
}
```

---

## 📚 Documentation

- [Installation Guide](docs/INSTALLATION.md) - Detailed setup, GPU configuration
- [Troubleshooting](docs/TROUBLESHOOTING.md) - Common issues and solutions

---

## 📄 License

MIT License

---

**Built using** [HuggingFace Transformers](https://huggingface.co/transformers) • [PyTorch](https://pytorch.org) • [WandB](https://wandb.ai)

