# Uzbek Embedding Research (uzbek_embedding_research)

This repository contains code, data processing, training, and evaluation utilities for building Uzbek-language embedding models for research purposes.

Structure

- backend/ - FastAPI service, evaluation and embeddings storage
- research/ - preprocessing, training scripts, notebooks, analysis and visualization
- docs/ - methodological writeups and experiment descriptions

Quickstart

1. Install backend dependencies:

```bash
cd backend
pip install -r requirements.txt
```

2. Run the API server:

```bash
uvicorn main:app --reload --port 8000
```

3. Reproduce experiments:
- Use notebooks in research/notebooks
- Run research/training/train_embeddings.py scripts to fine-tune and save embeddings

Notes
- Python 3.10+ recommended
- GPU recommended for fine-tuning transformer models