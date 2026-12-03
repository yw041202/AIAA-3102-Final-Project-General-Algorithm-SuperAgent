"""Deterministic raw-text features; no labels, downloads or language models."""
import numpy as np

FEATURE_NAMES = (
    "character_count", "word_count", "mean_word_length", "question_count",
    "exclamation_count", "digit_count", "digit_ratio", "uppercase_ratio",
)


def style_matrix(texts):
    rows = []
    for text in texts:
        words = text.split()
        digits = sum(c.isdecimal() for c in text)
        cased = sum(c.islower() or c.isupper() for c in text)
        rows.append([len(text), len(words),
                     sum(map(len, words)) / len(words) if words else 0,
                     text.count("?") + text.count("？"),
                     text.count("!") + text.count("！"), digits,
                     digits / len(text) if text else 0,
                     sum(c.isupper() for c in text) / cased if cased else 0])
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))
