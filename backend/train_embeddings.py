from typing import List, Iterable
import os
from research.training.train_embeddings import (
    get_transformer_embeddings,
    fine_tune_mbert,
    fine_tune_xlmr,
    fine_tune_labse,
    fine_tune_laser,
    save_embeddings as research_save,
)


def embed_texts(texts: Iterable[str], model_name: str = "bert-base-multilingual-cased"):
    return get_transformer_embeddings(texts, model_name=model_name)


def fine_tune(model_key: str, texts: List[str], output_dir: str, **kwargs):
    os.makedirs(output_dir, exist_ok=True)
    if model_key.lower() in ("mbert", "bert", "bert-base-multilingual-cased"):
        return fine_tune_mbert(texts, output_dir, **kwargs)
    if model_key.lower() in ("xlmr", "xlm-roberta-base"):
        return fine_tune_xlmr(texts, output_dir, **kwargs)
    if model_key.lower() in ("labse", "sentence-transformers/labse"):
        return fine_tune_labse(texts, output_dir, **kwargs)
    if model_key.lower() in ("laser",):
        return fine_tune_laser(texts, output_dir, **kwargs)
    # default
    return fine_tune_mbert(texts, output_dir, **kwargs)


def save(embeddings: Iterable, path: str = "backend/embeddings/embeddings.npy") -> str:
    return research_save(embeddings, path)
