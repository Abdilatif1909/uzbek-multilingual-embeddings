from typing import List, Tuple
from research.preprocessing.uzbek_cleaner import clean_text


def preprocess_text(text: str, do_stem: bool = True, remove_sw: bool = True) -> Tuple[str, List[str]]:
    """Return normalized text and tokens using research preprocessing utilities."""
    norm, toks = clean_text(text, do_stem=do_stem, remove_sw=remove_sw)
    return norm, toks


def preprocess_batch(texts: List[str], **kwargs):
    return [preprocess_text(t, **kwargs) for t in texts
]
