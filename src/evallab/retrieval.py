"""BM25 retrieval over the paragraph corpus, plus retrieval metrics.

BM25 is the standard lexical baseline: it scores a document by how many query
words it contains, weighting rare words more and damping repeated words and
long documents. It is used here because it is transparent, has no API cost,
and is a fair baseline that a reviewer can reproduce exactly.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

STOP = {"the", "a", "an", "of", "in", "on", "and", "or", "to", "is", "was", "what", "which", "who", "when",
        "where", "how", "did", "does", "do", "for", "by", "with", "as", "at", "from", "that", "this", "it"}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.vec = CountVectorizer(tokenizer=_tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(texts).tocsc().astype(float)
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * dl / dl.mean())
        tf = tf.tocoo()
        weights = tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.w = sparse.csr_matrix((weights, (tf.row, tf.col)), shape=tf.shape).tocsc()

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        cols = q.indices
        if len(cols) == 0:
            return np.zeros(self.w.shape[0])
        return np.asarray(self.w[:, cols] @ (self.idf[cols] * q.data)).ravel()

    def top_k(self, query: str, k: int) -> list[int]:
        s = self.scores(query)
        # Full stable sort: ties go to the lower paragraph index, so results don't
        # depend on numpy's partition algorithm (argpartition breaks ties arbitrarily).
        return np.argsort(-s, kind="stable")[:k].tolist()


def recall_at_k(ranked: list[list[int]], gold: list[int], k: int) -> float:
    return float(np.mean([g in r[:k] for r, g in zip(ranked, gold)]))


def mrr(ranked: list[list[int]], gold: list[int]) -> float:
    out = []
    for r, g in zip(ranked, gold):
        out.append(1 / (r.index(g) + 1) if g in r else 0.0)
    return float(np.mean(out))
