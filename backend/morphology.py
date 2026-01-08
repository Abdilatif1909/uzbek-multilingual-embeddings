import re
from typing import List, Tuple

SUFFIX_PATTERNS = [r"(lari|lar|ning|ni|ga|da|dan|miz|lik|chi)$"]


def naive_segment(word: str) -> Tuple[str, List[str]]:
    """Return (stem, [suffixes]) using simple regex suffix stripping."""
    if not word:
        return "", []
    w = word.lower()
    suffixes = []
    stem = w
    for pat in SUFFIX_PATTERNS:
        m = re.search(pat, stem)
        if m:
            suffixes.append(m.group(1))
            stem = re.sub(pat, "", stem)
    return stem, suffixes


def analyze_text(text: str) -> List[Tuple[str, str, List[str]]]:
    """Analyze each token and return tuples (token, stem, suffixes)."""
    toks = re.split(r"[^\w'-]+", text.lower())
    toks = [t for t in toks if t]
    return [(t, *naive_segment(t)) for t in toks]


if __name__ == "__main__":
    print(analyze_text("Kitoblari juda yaxshi edi"))
