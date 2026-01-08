from collections import Counter
from typing import Iterable, Dict, Tuple


def token_frequencies(token_lists: Iterable[Iterable[str]]) -> Dict[str, int]:
    c = Counter()
    for toks in token_lists:
        c.update(toks)
    return dict(c)


def vocabulary_size(token_lists: Iterable[Iterable[str]]) -> int:
    return len(set(tok for toks in token_lists for tok in toks))


def top_n_tokens(token_lists: Iterable[Iterable[str]], n: int = 50) -> Tuple[list, dict]:
    freqs = token_frequencies(token_lists)
    top = sorted(freqs.items(), key=lambda x: x[1], reverse=True)[:n]
    return top, freqs
