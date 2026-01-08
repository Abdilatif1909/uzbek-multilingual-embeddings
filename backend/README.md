# Backend for Uzbek Embedding Research

This backend provides FastAPI endpoints to embed Uzbek text, compare texts, and run simple evaluations.

Run:

pip install -r requirements.txt
uvicorn main:app --reload --port 8000

Endpoints:
- POST /embed-text { text, model } -> returns embedding
- POST /compare-texts { text1, text2, model } -> cosine similarity
- POST /evaluate -> runs a placeholder clustering evaluation

Embeddings are saved to backend/embeddings/
