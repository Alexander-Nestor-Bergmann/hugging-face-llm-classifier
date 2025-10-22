# Troubleshooting

## Installation

**UV not found**
```bash
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
```

**Import errors**
```bash
uv sync --reinstall
```

## GPU/CUDA

**CUDA not available**
```bash
# Check GPU
nvidia-smi

# Reinstall PyTorch
uv pip uninstall torch
uv add "torch>=2.0.0" --extra-index-url https://download.pytorch.org/whl/cu118
```

**Apple Silicon MPS not working**
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## Memory

**CUDA out of memory**
```yaml
# Reduce batch size
training:
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 4
  fp16: true  # Saves ~50% memory
```

**CPU out of memory**
```yaml
training:
  dataloader_num_workers: 0
```

## Training

**Training slow**
- Check GPU is being used (`nvidia-smi`)
- Enable mixed precision (`fp16: true`)
- Increase batch size if memory allows

**NaN loss**
- Reduce learning rate (`learning_rate: 0.00001`)
- Add gradient clipping (`max_grad_norm: 1.0`)
- Check for NaN in data

**Poor performance (F1 < 0.75)**
- Tune learning rate (try `2e-5`, `3e-5`, `5e-5`)
- Train more epochs
- Try different model (`roberta-base`)

## Data

**File not found**
```bash
# Check path in config matches your data location
ls -lh data/raw/corona_tweets.csv
```

**Column name mismatch**
```yaml
# Update config
data:
  text_column: "your_text_column"
  label_column: "your_label_column"
```

## Inference

**Model not loading**
```bash
# Check all required files exist
ls -lh models/best_model/
# Should have: config.json, pytorch_model.bin, tokenizer files
```

**Slow predictions**
```python
# Use batch prediction
results = classifier.predict_batch(texts, batch_size=32)
```

## WandB

**Not logging**
```bash
# Set API key
export WANDB_API_KEY="your_key"

# Enable in config
training:
  use_wandb: true
```

## Get Help

1. Enable debug mode: `--debug`
2. Check logs in console output
3. Open GitHub issue with:
   - Error message
   - System info (`nvidia-smi`, Python version)
   - Config file

---

[← Back to README](../README.md)
