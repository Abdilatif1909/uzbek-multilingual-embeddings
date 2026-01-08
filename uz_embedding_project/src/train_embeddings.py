import os
import json
from typing import List

from gensim.models import Word2Vec
from embeddings_xlmr import XLMREmbedder
from preprocessing import preprocess_text


# ==============================
# CONFIGURATION
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "corpus.txt")
W2V_MODEL_PATH = "models/fasttext_uz.model"
XLMR_EMB_PATH = "models/xlmr_embeddings.json"

VECTOR_SIZE = 300
WINDOW = 5
MIN_COUNT = 2
EPOCHS = 10


# ==============================
# FASTTEXT / WORD2VEC TRAINING
# ==============================

def train_word2vec(sentences: List[List[str]]) -> Word2Vec:
    """
    Train Word2Vec (FastText-like) embedding model.
    """
    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        workers=4,
        epochs=EPOCHS
    )
    return model


# ==============================
# XLM-R EMBEDDING EXTRACTION
# ==============================

def generate_xlmr_embeddings(sentences: List[str]) -> dict:
    """
    Generate sentence-level embeddings using XLM-R.
    """
    xlmr = XLMREmbedder()
    embeddings = {}

    for idx, sent in enumerate(sentences):
        emb = xlmr.encode(sent)
        embeddings[f"sent_{idx}"] = emb.tolist()

    return embeddings


# ==============================
# MAIN PIPELINE
# ==============================

def main():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Corpus file not found.")

    # Load corpus
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw_sentences = f.readlines()

    # Preprocess for Word2Vec
    tokenized_sentences = [
        preprocess_text(sent).split()
        for sent in raw_sentences
        if sent.strip()
    ]

    print("Training Word2Vec (FastText-based) model...")
    w2v_model = train_word2vec(tokenized_sentences)

    os.makedirs("models", exist_ok=True)
    w2v_model.save(W2V_MODEL_PATH)

    print(f"Word2Vec model saved to {W2V_MODEL_PATH}")

    # XLM-R embeddings
    print("Generating XLM-R sentence embeddings...")
    xlmr_embeddings = generate_xlmr_embeddings(raw_sentences)

    with open(XLMR_EMB_PATH, "w", encoding="utf-8") as f:
        json.dump(xlmr_embeddings, f, ensure_ascii=False)

    print(f"XLM-R embeddings saved to {XLMR_EMB_PATH}")


if __name__ == "__main__":
    main()
