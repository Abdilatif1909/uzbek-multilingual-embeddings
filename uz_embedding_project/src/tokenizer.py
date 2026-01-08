import re
from typing import List


def simple_tokenize(text: str) -> List[str]:
    """Very small tokenizer: lowercase, split on whitespace and punctuation."""
    if not isinstance(text, str):
        return []
    t = text.lower()
    # split on non-word characters except apostrophe and hyphen
    toks = re.split(r"[^\w'-]+", t)
    toks = [t for t in toks if t]
    return toks


def load_hf_tokenizer(model_name: str = "bert-base-multilingual-cased"):
    """Attempt to load a HuggingFace tokenizer. Returns None if transformers not available."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_name)
    except Exception:
        return None
