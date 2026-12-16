"""Compressed word-to-image posting lists for L2-normalized TF-IDF."""
from dataclasses import dataclass

import numpy as np


@dataclass
class InvertedIndex:
    size: int
    offsets: np.ndarray
    rows: np.ndarray
    weights: np.ndarray

    @classmethod
    def build(cls, matrix):
        words, rows = np.nonzero(matrix.T)
        offsets = np.zeros(matrix.shape[1] + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(words, minlength=matrix.shape[1]))
        return cls(len(matrix), offsets, rows.astype(np.int32), matrix[rows, words])

    @property
    def nbytes(self):
        return self.offsets.nbytes + self.rows.nbytes + self.weights.nbytes

    def score(self, query):
        if query.shape != (len(self.offsets) - 1,):
            raise ValueError("Query and vocabulary dimensions disagree")
        scores = np.zeros(self.size, dtype=np.result_type(query, self.weights))
        for word in np.flatnonzero(query):
            start, end = self.offsets[word:word + 2]
            # Each document occurs at most once per word.
            scores[self.rows[start:end]] += query[word] * self.weights[start:end]
        return scores
