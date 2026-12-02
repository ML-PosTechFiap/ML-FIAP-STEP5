"""BM25 over the manual chunks and reciprocal rank fusion: the lexical half of the hybrid retrieval.

Dense embeddings handle paraphrases ("old phone charger" → power adapter); BM25 handles exact words and codes
("E102", "paper clip") that a small embedding model blurs. Both are standard and need no new dependency.
"""

import math
from collections import Counter

import numpy as np

from src.rag.evidence import stems


class Bm25Index:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokens = [Counter(stems(text)) for text in texts]
        self.lengths = np.array([sum(counter.values()) for counter in self.tokens], dtype=float)
        self.average_length = float(self.lengths.mean()) if len(texts) else 0.0
        document_frequency = Counter(word for counter in self.tokens for word in counter)
        total = len(texts)
        self.idf = {
            word: math.log(1 + (total - count + 0.5) / (count + 0.5)) for word, count in document_frequency.items()
        }

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of the query against every text; 0 for texts that share no word with it."""
        result = np.zeros(len(self.tokens))
        if not self.average_length:
            return result
        for word in set(stems(query)):
            idf = self.idf.get(word)
            if idf is None:
                continue
            for position, counter in enumerate(self.tokens):
                frequency = counter.get(word, 0)
                if frequency:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[position] / self.average_length)
                    result[position] += idf * frequency * (self.k1 + 1) / (frequency + norm)
        return result


def reciprocal_rank_fusion(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Sum of 1 / (k + rank) over the rankings. Items with a zero score get no vote in that ranking (a ranking made
    of ties would otherwise vote by position)."""
    fused = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        order = [position for position in np.argsort(-scores, kind="stable") if scores[position] > 0]
        for rank, position in enumerate(order, start=1):
            fused[position] += 1.0 / (k + rank)
    return fused
