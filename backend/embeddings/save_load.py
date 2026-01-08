import os
import numpy as np
from typing import Iterable, List

EMB_DIR = os.path.join(os.path.dirname(__file__))
os.makedirs(EMB_DIR, exist_ok=True)


def save_embeddings(embeddings: Iterable, path: str) -> str:
    """Save embeddings (list or array) to a numpy .npy file under backend/embeddings.
    Returns the absolute path saved."""
    abspath = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
    d = os.path.dirname(abspath)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)
    arr = np.array(embeddings)
    np.save(abspath, arr)
    return abspath


def load_embeddings(path: str):
    abspath = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
    if not os.path.exists(abspath):
        return None
    return np.load(abspath, allow_pickle=True)
