# Installation Guide

## Quick Install

```bash
# 1. Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Setup project
git clone <REPO_URL>
cd fine-tuned-llm-classifier
uv venv && uv sync

# 3. Verify
uv run python -c "import torch, transformers; print('✅ Ready!')"
uv run pytest tests/ -q
```

## System Requirements

**Minimum**: Python 3.10+, 4GB RAM, 5GB disk
**Recommended**: NVIDIA GPU (6GB+ VRAM), 16GB RAM, SSD

## GPU Setup

### NVIDIA (CUDA)

```bash
# Check GPU
nvidia-smi

# If CUDA not detected
uv add "torch>=2.0.0" --extra-index-url https://download.pytorch.org/whl/cu118
```

### Apple Silicon

```bash
# MPS works automatically with PyTorch 2.0+
python -c "import torch; print(torch.backends.mps.is_available())"
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## Environment Config

```bash
# Create .env
cp .env.example .env

# Add WandB key (optional)
echo "WANDB_API_KEY=your_key" >> .env
```

## Common Issues

**UV not found**: `echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc`

**CUDA not working**: Reinstall PyTorch with correct CUDA version

**Out of memory**: Reduce batch size in config:
```yaml
training:
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 4
```

---

[← Back to README](../README.md)
