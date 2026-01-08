from fastapi import APIRouter
from pydantic import BaseModel
from typing import List

from backend.datasets import load_sample_corpus
from backend.embeddings.save_load import save_embeddings, load_embeddings
from backend.evaluation.metrics import cosine_similarity
from research.preprocessing.uzbek_cleaner import clean_text
from research.training.train_embeddings import get_transformer_embeddings

router = APIRouter()


class TextReq(BaseModel):
    text: str
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class CompareReq(BaseModel):
    text1: str
    text2: str
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@router.post("/embed")
async def embed(req: TextReq):
    norm, toks = clean_text(req.text)
    vecs = get_transformer_embeddings([norm], model_name=req.model)
    vec = vecs[0].tolist()
    save_embeddings([vec], "backend/embeddings/last.npy")
    return {"embedding": vec}


@router.post("/compare")
async def compare(req: CompareReq):
    n1, _ = clean_text(req.text1)
    n2, _ = clean_text(req.text2)
    v = get_transformer_embeddings([n1, n2], model_name=req.model)
    sim = float(cosine_similarity(v[0], v[1]))
    return {"cosine": sim}


@router.get("/sample_corpus")
async def sample_corpus():
    return {"samples": load_sample_corpus()}
