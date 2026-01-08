from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from typing import List
import uvicorn

from src import preprocessing, tokenizer, train_embeddings, evaluate

app = FastAPI(title="Uzbek Embedding API")


class TextsRequest(BaseModel):
    texts: List[str]


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/preprocess")
async def preprocess_texts(request: TextsRequest):
    processed = [preprocessing.basic_preprocess(t) for t in request.texts]
    return {"processed": processed}


@app.post("/train")
async def train_endpoint():
    # minimal synchronous training call
    model_path = train_embeddings.train_dummy()
    return {"model_path": model_path}


@app.post("/embed")
async def embed_texts(request: TextsRequest):
    toks = [tokenizer.simple_tokenize(t) for t in request.texts]
    embeddings = [train_embeddings.mock_embed(t) for t in toks]
    return {"embeddings": embeddings}


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
