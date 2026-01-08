# Uzbek Embedding Project

This project provides a minimal, runnable template for training and evaluating Uzbek-language embeddings. It includes a FastAPI backend, a small src package with preprocessing, morphology, tokenizer, training and evaluation modules, and a Vite + React + Tailwind frontend skeleton.

Requirements
- Python 3.10+
- Node.js (for frontend)

Quickstart (backend)

1. Create a virtual environment and install Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. Start the FastAPI backend:

```bash
./run.sh
# or
uvicorn backend.main:app --reload --port 8000
```

Frontend (dev)

1. cd app/interface
2. npm install
3. npm run dev

Project layout

- backend/main.py - FastAPI app exposing basic endpoints
- src/ - core python modules (preprocessing, morphology, tokenizer, training, evaluation, utils)
- app/interface/ - Vite + React + Tailwind frontend skeleton

Notes
- This is a minimal starter; replace model names and implementations with production-ready code when needed.
