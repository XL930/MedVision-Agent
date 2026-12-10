"""Deterministic TF-IDF features for Chinese text and English technical terms."""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

import numpy as np


TOKENS = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
DASHES = str.maketrans("‐‑‒–—−", "------")
ENGLISH_WEIGHT = 2.0


def tokenize(text: str) -> list[str]:
    """Keep English terms intact and derive Chinese bigrams and trigrams."""
    normalized = unicodedata.normalize("NFKC", text).translate(DASHES).casefold()
    features = []
    for match in TOKENS.finditer(normalized):
        token = match.group()
        if token.isascii():
            features.append(token)
        else:
            for size in (2, 3):
                features.extend(token[i:i + size] for i in range(len(token) - size + 1))
    return features


class TfidfVectorizer:
    def __init__(self, terms: Sequence[str], idf: np.ndarray):
        self.terms = tuple(terms)
        self.idf = np.asarray(idf, dtype=np.float64)
        self.vocabulary = {term: i for i, term in enumerate(self.terms)}
        if (len(self.vocabulary) != len(self.terms) or self.idf.shape != (len(self.terms),)
                or not np.isfinite(self.idf).all() or np.any(self.idf <= 0)):
            raise ValueError("Invalid TF-IDF vocabulary or IDF weights")

    @classmethod
    def fit_transform(cls, texts: Sequence[str]):
        counts = [Counter(tokenize(text)) for text in texts]
        document_frequency = Counter(term for count in counts for term in count)
        terms = sorted(document_frequency)
        frequencies = np.array([document_frequency[term] for term in terms], dtype=np.float64)
        idf = 1 + np.log((1 + len(counts)) / (1 + frequencies))
        vectorizer = cls(terms, idf)
        return vectorizer, vectorizer._transform_counts(counts)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        return self._transform_counts([Counter(tokenize(text)) for text in texts])

    def _transform_counts(self, counts: Sequence[Counter]) -> np.ndarray:
        vectors = np.zeros((len(counts), len(self.terms)), dtype=np.float64)
        for row, count in enumerate(counts):
            for term, frequency in count.items():
                column = self.vocabulary.get(term)
                if column is not None:
                    weight = ENGLISH_WEIGHT if term.isascii() else 1.0
                    vectors[row, column] = (1 + np.log(frequency)) * self.idf[column] * weight
        return vectors
