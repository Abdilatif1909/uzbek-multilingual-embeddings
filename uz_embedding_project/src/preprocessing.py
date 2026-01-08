import re

def preprocess_text(text: str) -> str:
    """
    Basic preprocessing for Uzbek text:
    - lowercase
    - remove punctuation
    - normalize spaces
    """
    if not text:
        return ""

    text = text.lower()

    # remove punctuation
    text = re.sub(r"[^\w\s’]", " ", text)

    # normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text
