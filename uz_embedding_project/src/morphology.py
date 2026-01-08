"""Minimal morphology utilities for Uzbek.

This is a lightweight placeholder showing how morphological segmentation could be wired into the project.
"""

from typing import List

# naive common suffixes (illustrative only)
COMMON_SUFFIXES = ['lar', 'larimiz', 'ingiz', 'ingizlar', 'ning', 'ni', 'ga', 'da', 'dan', 'mi', 'lik']


def segment_word(word: str) -> List[str]:
    """Naively split a word into stem + suffix if matches a known suffix.
    Returns list of segments (stem first, then suffix) or [word] if no split found.
    """
    if not word:
        return []
    for s in sorted(COMMON_SUFFIXES, key=len, reverse=True):
        if word.endswith(s) and len(word) > len(s) + 1:
            stem = word[: -len(s)]
            return [stem, s]
    return [word]


def segment_text(text: str) -> List[List[str]]:
    """Segment each token in text into morphological pieces."""
    tokens = text.split()
    return [segment_word(t) for t in tokens]
