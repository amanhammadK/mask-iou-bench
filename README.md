# MedImage-Seg

This repository implements a Machine Learning pipeline for fine-tuning a HuggingFace Transformer model using PyTorch, specifically configured for financial sentiment analysis.

## Features
- **Data Loading:** Custom data loading and preprocessing scripts.
- **Training Pipeline:** Complete PyTorch training loop via HuggingFace `Trainer`.
- **Inference Script:** Lightweight script to load the compiled model and run predictions.
- **Jupyter Notebook:** Interactive environment for data exploration and evaluating the model.

## Installation & Setup

1. Install dependencies using `uv`:
   ```bash
   pip install uv
   uv pip install -e .[dev]
   ```

2. Run the tests to verify the setup:
   ```bash
   pytest
   ```

3. Launch the Jupyter Notebook:
   ```bash
   jupyter lab
   ```

4. Alternatively, trigger the training loop directly from the CLI:
   ```bash
   python src/train.py
   ```
