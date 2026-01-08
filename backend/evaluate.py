import os
from typing import List, Optional, Any
import numpy as np

from backend.embeddings.save_load import load_embeddings
from backend.evaluation.metrics import cosine_similarity, mean_vector
from backend.evaluation.clustering import clustering_scores
from backend.evaluation.visualization import plot_tsne, plot_pca
from research.preprocessing.uzbek_cleaner import clean_text
from research.training.train_embeddings import get_transformer_embeddings


def word_similarity(word1: str, word2: str, embeddings_path: str) -> float:
    """Compute cosine similarity between two word vectors if an embeddings file exists mapping words to vectors.
    This is a placeholder: expects embeddings_path to be a numpy file of shape (n, dim) without word index.
    """
    arr = load_embeddings(embeddings_path)
    if arr is None:
        return 0.0
    # placeholder: compute similarity between averaged tokens from hashed positions
    v1 = _pseudo_vector_for_word(word1, arr.shape[1])
    v2 = _pseudo_vector_for_word(word2, arr.shape[1])
    return float(cosine_similarity(v1, v2))


def analogy_test(a: str, b: str, c: str, embeddings_path: str) -> Optional[str]:
    """Solve analogy a is to b as c is to ? using vector arithmetic on loaded embeddings.
    This function is a lightweight placeholder using pseudo-vectors.
    """
    arr = load_embeddings(embeddings_path)
    if arr is None:
        return None
    dim = arr.shape[1]
    va = _pseudo_vector_for_word(a, dim)
    vb = _pseudo_vector_for_word(b, dim)
    vc = _pseudo_vector_for_word(c, dim)
    target = vb - va + vc
    # choose nearest pseudo-word by cosine among sample candidate words derived from arr rows
    # here we generate a deterministic set of candidate words from small vocabulary
    candidates = ["salom", "dunyo", "kitob", "maktab", "oila", "ish", "uy"]
    best = None
    best_score = -1.0
    for w in candidates:
        vec = _pseudo_vector_for_word(w, dim)
        score = cosine_similarity(target, vec)
        if score > best_score:
            best_score = score
            best = w
    return best


def intrinsic_evaluation(embeddings_path: str) -> dict:
    """Run a set of intrinsic evaluations and return metric dict.
    Placeholder implementation returning sample scores."""
    scores = {
        "word_similarity": 0.0,
        "analogy_accuracy": 0.0,
    }
    # attempt to compute a sample similarity
    try:
        scores["word_similarity"] = word_similarity("salom", "dunyo", embeddings_path)
        ans = analogy_test("king", "queen", "man", embeddings_path)
        scores["analogy_example"] = ans
    except Exception:
        pass
    return scores


def _pseudo_vector_for_word(word: str, dim: int):
    import numpy as np
    seed = sum(ord(c) for c in word) % (2 ** 32)
    rng = np.random.RandomState(seed)
    return rng.rand(dim)


def embed(texts: List[str], model_name: str = "bert-base-multilingual-cased") -> Any:
    cleaned = [clean_text(t)[0] for t in texts]
    return get_transformer_embeddings(cleaned, model_name=model_name)


def compare_texts(text1: str, text2: str, model_name: str = "bert-base-multilingual-cased") -> float:
    vecs = embed([text1, text2], model_name=model_name)
    return float(cosine_similarity(vecs[0], vecs[1]))


def run_clustering_eval(texts: List[str], model_name: str = "bert-base-multilingual-cased") -> dict:
    vecs = embed(texts, model_name=model_name)
    return clustering_scores(vecs)


def visualize_embeddings(texts: List[str], model_name: str = "bert-base-multilingual-cased"):
    vecs = embed(texts, model_name=model_name)
    fig = plot_tsne(vecs)
    return fig
