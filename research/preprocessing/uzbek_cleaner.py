import re
from typing import List, Tuple

# small Uzbek stopword list (not exhaustive)
STOPWORDS = set([
    "va",
    "bir",
    "bu",
    "ning",
    "ni",
    "o'",
    "men",
    "sen",
    "u",
    "biz",
    "siz",
    "lar",
])

# common suffixes for naive stemming
SUFFIXES = ["lari", "lar", "ning", "ni", "ga", "da", "dan", "ni", "miz", "lik", "chi"]


def normalize_quotes(text: str) -> str:
    # normalize various apostrophes/quotes to U+02BB (ʻ) or ascii apostrophe
    if not isinstance(text, str):
        return ""
    t = text
    # common variants: ‘ ’ ` ' ʼ ʿ
    t = t.replace("‘", "'").replace("’", "'").replace('`', "'")
    t = t.replace('ʼ', "'").replace('ʿ', "'")
    # normalize Uzbek specific (g‘, o‘) using ascii apostrophe for simplicity
    t = re.sub(r"g[‘’'`ʼʿ]", "g'", t)
    t = re.sub(r"o[‘’'`ʼʿ]", "o'", t)
    return t


def normalize_text(text: str) -> str:
    t = text.lower()
    t = normalize_quotes(t)
    # remove punctuation except apostrophe and hyphen
    t = re.sub(r"[^\w\s'-]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokenize(text: str) -> List[str]:
    t = normalize_text(text)
    toks = re.split(r"[^\w'-]+", t)
    toks = [tok for tok in toks if tok]
    return toks


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS]


def stem_token(token: str) -> str:
    # naive rule-based suffix stripping
    for suf in SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 2:
            return token[: -len(suf)]
    return token


def clean_text(text: str, do_stem: bool = True, remove_sw: bool = True) -> Tuple[str, List[str]]:
    """Return cleaned string and list of tokens.

    Example:
    >>> clean_text("Men kitobni o'qidim")
    ("men kitobni o'qidim", ["men", "kitobni", "o'qidim"]) or with stopwords removed/stemmed
    """
    if not isinstance(text, str):
        return "", []
    norm = normalize_text(text)
    toks = tokenize(norm)
    if remove_sw:
        toks = remove_stopwords(toks)
    if do_stem:
        toks = [stem_token(t) for t in toks]
    return norm, toks
