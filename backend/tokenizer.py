import re
from typing import List, Optional

from research.preprocessing.uzbek_cleaner import normalize_text


def simple_tokenize(text: str) -> List[str]:
    t = normalize_text(text)
    toks = re.split(r"[^\w'-]+", t)
    toks = [tok for tok in toks if tok]
    return toks


def load_hf_tokenizer(model_name: str = "bert-base-multilingual-cased"):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name)
    except Exception:
        return None
