# Experiment Setup

This document contains instructions to reproduce the experiments used in the Uzbek embedding research.

Datasets
- Use Uzbek web-crawled corpora, Wikipedia (Uzbek), and oriented academic corpora when available.
- Place dataset text files under research/datasets/ or mount externally and update paths in training scripts.

Preprocessing
- Normalization: replace Uzbek apostrophes g‘/o‘ with ASCII-style g'/o'
- Tokenization: preserve apostrophes and hyphens
- Remove punctuation and stopwords
- Optional simple stemming by suffix stripping

Training hyperparameters (example)
- Models: mBERT, XLM-R
- Optimizer: AdamW
- Learning rate: 2e-5 (fine-tuning), 5e-5 (small experiments)
- Batch size: 8-32 depending on GPU
- Epochs: 1-3 for quick experiments, more for full training

Saving
- Fine-tuned model directories saved to backend/models/<model_name> or research/models/
- Extracted sentence embeddings saved to backend/embeddings/*.npy

Reproducibility
- Record environment: Python 3.10+, torch version, transformers version
- Use deterministic seeds where possible

Commands
- Install dependencies: pip install -r backend/requirements.txt
- Run a training script in research/training or use the notebooks in research/notebooks
