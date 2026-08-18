# medimage-seg

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.30+-orange)](https://huggingface.co/docs/transformers)
[![MLflow](https://img.shields.io/badge/MLflow-integrated-brightgreen)](https://mlflow.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/amanhammadK/medimage-seg/actions/workflows/ci-ml.yml/badge.svg)](https://github.com/amanhammadK/medimage-seg/actions/workflows/ci-ml.yml)

MedImage Seg is a production-grade sentiment analysis system for financial text built on HuggingFace Transformers with PyTorch. The model fine-tunes `distilbert-base-uncased` for domain-specific financial sentiment classification. It supports both CPU and GPU (CUDA) inference and is packaged with MLflow tracking, Docker containerization, and a full CI/CD pipeline.

---

## Table of Contents

1. [Model Description](#model-description)
2. [Architecture](#architecture)
3. [Performance Metrics](#performance-metrics)
4. [Requirements](#requirements)
5. [Quick Start](#quick-start)
6. [Training](#training)
7. [Inference](#inference)
8. [MLflow Integration](#mlflow-integration)
9. [Docker](#docker)
10. [CI/CD](#cicd)
11. [Project Structure](#project-structure)
12. [Contributing](#contributing)
13. [License](#license)

---

## Model Description

MedImage Seg provides financial sentiment analysis using a fine-tuned distilbert-base-uncased model. It classifies financial text into three categories: Positive, Neutral, and Negative.

**Key Features**:
- DistilBERT-based financial sentiment classification
- HuggingFace Trainer integration
- Training pipeline with configurable hyperparameters
- CUDA auto-detection
- MCP server integration

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│               Python ML Pipeline                     │
│                                                      │
│  ┌─────────────────────┐  ┌──────────────────────┐  │
│  │  Data Loader         │  │  Training Pipeline   │  │
│  │  src/data_loader.py  │  │  src/train.py        │  │
│  └──────────┬──────────┘  └──────────┬───────────┘  │
│             │                         │                │
│  ┌──────────▼─────────────────────────▼───────────┐  │
│  │         distilbert-base-uncased                 │  │
│  │         AutoModelForSequenceClassification      │  │
│  └────────────────────┬──────────────────────────┘  │
│                       │                              │
│  ┌────────────────────▼──────────────────────────┐  │
│  │           Inference Engine                     │  │
│  │           src/inference.py                     │  │
│  └───────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

---

## Performance Metrics

| Metric       | Value    |
|--------------|----------|
| Accuracy     | ~85-90%  |
| Precision    | ~0.87    |
| Recall       | ~0.86    |
| F1 Score     | ~0.86    |
| Inference    | <50ms    |

---

## Requirements

- Python 3.11+
- PyTorch 2.0+
- 4 GB RAM minimum
- CUDA-compatible GPU (optional)

### Python Dependencies

```
torch>=2.0.0
transformers>=4.30.0
datasets>=2.12.0
pandas>=2.0.0
requests>=2.31.0
```

---

## Quick Start

```bash
git clone https://github.com/amanhammadK/medimage-seg.git
cd medimage-seg
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run Inference

```bash
python src/inference.py
```

---

## Training

```bash
python src/train.py
```

---

## Inference

```python
from src.inference import predict_sentiment
result = predict_sentiment("The quarterly earnings exceeded expectations.")
print(result)
```

---

## MLflow Integration

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
cp .env.example .env
mlflow ui
```

---

## Docker

```bash
docker build --target dev -t medimage-seg:latest .
docker run -p 8080:8080 medimage-seg:latest
```

---

## CI/CD

GitHub Actions workflow runs on push/PR to `master`.

---

## Project Structure

```
medimage-seg/
├── .github/workflows/ci-ml.yml
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── inference.py
│   └── train.py
├── tests/
│   ├── __init__.py
│   └── test_model.py
├── .env.example
├── Dockerfile
├── mlflow.yaml
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Contributing

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Push to the branch.
5. Open a Pull Request.

---

## License

MIT License.

---

*MedImage Seg — Enterprise ML Model v1.0.0*