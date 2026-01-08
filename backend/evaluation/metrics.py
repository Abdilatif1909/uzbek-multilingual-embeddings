import numpy as np
from typing import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return 0.0
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def mean_vector(vs: Sequence[Sequence[float]]):
    """Compute the element-wise mean of a sequence of vectors. Returns a numpy array.

    Empty or None entries are ignored. If no valid vectors remain, returns an empty numpy array.
    """
    arrs = [np.asarray(v, dtype=float) for v in vs if v is not None and hasattr(v, '__len__') and len(v) > 0]
    if not arrs:
        return np.array([])
    try:
        stacked = np.stack(arrs)
    except Exception:
        # Fallback: convert to 2D array manually
        stacked = np.array(arrs)
    return np.mean(stacked, axis=0)


def l2_norm(vec: Sequence[float]) -> float:
    """Return the L2 norm of a vector (0.0 for empty input)."""
    v = np.asarray(vec, dtype=float)
    if v.size == 0:
        return 0.0
    return float(np.linalg.norm(v))
