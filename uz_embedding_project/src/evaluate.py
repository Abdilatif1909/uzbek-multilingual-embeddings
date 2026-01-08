import os
import numpy as np
from typing import List, Tuple

from gensim.models import Word2Vec
from embeddings_xlmr import XLMREmbedder


# ==============================
# XLM-R EMBEDDING INITIALIZATION
# ==============================

xlmr = XLMREmbedder()


# ==============================
# BASIC COSINE SIMILARITY
# ==============================

def cosine(a: List[float], b: List[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    """
    a = np.array(a)
    b = np.array(b)

    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ==============================
# XLM-R SENTENCE SIMILARITY
# ==============================

def xlmr_sentence_similarity(text1: str, text2: str) -> float:
    """
    Compute semantic similarity between two Uzbek sentences using XLM-R.
    """
    emb1 = xlmr.encode(text1)
    emb2 = xlmr.encode(text2)
    return xlmr.cosine_similarity(emb1, emb2)


# ==============================
# WORD2VEC BASED FUNCTIONS
# ==============================

def most_similar_vector(
    query_vec: List[float],
    model: Word2Vec,
    topn: int = 5
) -> List[Tuple[str, float]]:
    """
    Return top-n most similar words to a query vector
    using Word2Vec keyed vectors.
    """
    try:
        sims = model.wv.similar_by_vector(query_vec, topn=topn)
        return [(word, float(score)) for word, score in sims]
    except Exception:
        return []


def evaluate_similarity(
    word1: str,
    word2: str,
    model_path: str
) -> float:
    """
    Compute word-level similarity using a trained Word2Vec model.
    """
    if not os.path.exists(model_path):
        return 0.0

    model = Word2Vec.load(model_path)

    if word1 in model.wv and word2 in model.wv:
        return float(model.wv.similarity(word1, word2))

    return 0.0


# ==============================
# MAIN EXPERIMENT (FOR TESTING)
# ==============================

if __name__ == "__main__":

    # Example sentences (Uzbek)
    text1 = "Sun’iy intellekt ta’lim tizimini rivojlantiradi"
    text2 = "AI texnologiyalari ta’lim sohasida muhim ahamiyatga ega"

    xlmr_sim = xlmr_sentence_similarity(text1, text2)

    print("XLM-R cosine similarity:", xlmr_sim)

    # Example Word2Vec evaluation (if model exists)
    w2v_model_path = "models/fasttext_uz.model"  # misol uchun

    word_sim = evaluate_similarity("ta’lim", "tizimi", w2v_model_path)
    print("Word2Vec word similarity:", word_sim)

