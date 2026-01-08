from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from typing import List
import uvicorn

from backend.api.routes import router as api_router
from research.preprocessing.uzbek_cleaner import clean_text
from research.training.train_embeddings import get_transformer_embeddings, save_embeddings
from backend.evaluation.metrics import cosine_similarity as cosine_sim
from backend.evaluation.clustering import clustering_scores

app = FastAPI(title="Uzbek Embedding Research API")
app.include_router(api_router, prefix="/api")


class TextRequest(BaseModel):
    text: str
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class CompareRequest(BaseModel):
    text1: str
    text2: str
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@app.post("/embed-text")
async def embed_text(req: TextRequest):
    cleaned = clean_text(req.text)[0]
    vecs = get_transformer_embeddings([cleaned], model_name=req.model)
    vec = vecs[0].tolist()
    save_embeddings([vec], "backend/embeddings/last_embedding.npy")
    return {"embedding": vec}


@app.post("/compare-texts")
async def compare_texts(req: CompareRequest):
    t1 = clean_text(req.text1)[0]
    t2 = clean_text(req.text2)[0]
    vecs = get_transformer_embeddings([t1, t2], model_name=req.model)
    sim = float(cosine_sim(vecs[0], vecs[1]))
    return {"cosine_similarity": sim}


@app.post("/evaluate")
async def evaluate_endpoint(model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
    samples = [
        "Salom dunyo",
        "Men maktabga boraman",
        "Kitob o'qimoqchiman",
        "Ishxonada uchrashuv bor",
    ]
    cleaned = [clean_text(s)[0] for s in samples]
    vecs = get_transformer_embeddings(cleaned, model_name=model)
    scores = clustering_scores(vecs)
    return {"clustering": scores}


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
