from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy import typing as npt

from vicinity.backends.base import AbstractBackend, BaseArgs
from vicinity.datatypes import Backend, QueryResult
from vicinity.utils import Metric


@dataclass
class BM25Args(BaseArgs):
    metric: Metric = Metric.COSINE
    k1: float = 1.5
    b: float = 0.75
    dim: int = 0


class BM25Backend(AbstractBackend[BM25Args]):
    argument_class = BM25Args

    def __init__(
        self,
        tf_matrix: npt.NDArray,
        arguments: BM25Args,
        doc_lengths: npt.NDArray | None = None,
        avg_dl: float = 0.0,
        df: npt.NDArray | None = None,
        idf: npt.NDArray | None = None,
    ) -> None:
        """Initialize the BM25 backend with a term-frequency matrix and precomputed statistics."""
        super().__init__(arguments)
        self._tf_matrix = tf_matrix
        n_docs, _n_terms = tf_matrix.shape
        self._doc_lengths = doc_lengths if doc_lengths is not None else tf_matrix.sum(axis=1)
        self._avg_dl = avg_dl if avg_dl > 0 else float(self._doc_lengths.mean()) if n_docs > 0 else 1.0
        self._df = df if df is not None else np.count_nonzero(tf_matrix, axis=0).astype(np.float64)
        self._idf = idf if idf is not None else self._compute_idf(n_docs)

    def _compute_idf(self, n_docs: int) -> npt.NDArray:
        """Compute IDF values for all terms."""
        return np.log((n_docs - self._df + 0.5) / (self._df + 0.5) + 1.0)

    @property
    def backend_type(self) -> Backend:
        """The type of the backend."""
        return Backend.BM25

    @property
    def dim(self) -> int:
        """The size of the vocabulary (number of terms)."""
        return self._tf_matrix.shape[1] if self._tf_matrix.ndim == 2 else 0

    def __len__(self) -> int:
        """The number of documents in the backend."""
        return self._tf_matrix.shape[0] if self._tf_matrix.ndim == 2 else 0

    @classmethod
    def from_vectors(
        cls: type[BM25Backend],
        vectors: npt.NDArray,
        metric: str | Metric = "cosine",
        k1: float = 1.5,
        b: float = 0.75,
        **kwargs: Any,
    ) -> BM25Backend:
        """Create a new BM25Backend instance from term-frequency vectors."""
        arguments = BM25Args(metric=Metric.COSINE, k1=k1, b=b, dim=vectors.shape[1])
        return cls(tf_matrix=vectors.astype(np.float64), arguments=arguments)

    @classmethod
    def from_inverted_index(
        cls: type[BM25Backend],
        inverted_index: dict[str, list[int]],
        doc_ids: list[str],
        vocab: list[str] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        **kwargs: Any,
    ) -> BM25Backend:
        """Create a new BM25Backend instance from an inverted index and document IDs."""
        if vocab is None:
            vocab = sorted(inverted_index.keys())
        term_to_idx = {t: i for i, t in enumerate(vocab)}
        n_docs = len(doc_ids)
        n_terms = len(vocab)
        tf_matrix = np.zeros((n_docs, n_terms), dtype=np.float64)
        for term, doc_indices in inverted_index.items():
            if term not in term_to_idx:
                continue
            col = term_to_idx[term]
            for doc_idx in doc_indices:
                if 0 <= doc_idx < n_docs:
                    tf_matrix[doc_idx, col] += 1.0
        arguments = BM25Args(metric=Metric.COSINE, k1=k1, b=b, dim=n_terms)
        return cls(tf_matrix=tf_matrix, arguments=arguments)

    def query(self, vectors: npt.NDArray, k: int) -> QueryResult:
        """Query the backend using BM25 scoring."""
        if k < 1:
            raise ValueError(f"k should be >= 1, is now {k}")

        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim == 1:
            vectors = vectors[None, :]

        k1 = self.arguments.k1
        b = self.arguments.b
        out: QueryResult = []

        for q_tf in vectors:
            scores = self._score_query(q_tf, k1, b)
            effective_k = min(k, len(self))
            if effective_k <= 0:
                out.append((np.array([], dtype=np.intp), np.array([], dtype=np.float64)))
                continue

            indices = np.argpartition(scores, -effective_k)[-effective_k:]
            sorted_indices = indices[np.argsort(scores[indices])[::-1]]
            sorted_scores = scores[sorted_indices]
            out.append((sorted_indices, sorted_scores))

        return out

    def _score_query(self, q_tf: npt.NDArray, k1: float, b: float) -> npt.NDArray:
        """Compute BM25 scores for a single query term-frequency vector."""
        scores = np.zeros(len(self), dtype=np.float64)
        nonzero_terms = np.nonzero(q_tf)[0]
        for term_idx in nonzero_terms:
            q_freq = q_tf[term_idx]
            tf_col = self._tf_matrix[:, term_idx]
            doc_mask = tf_col > 0
            if not np.any(doc_mask):
                continue
            tf_vals = tf_col[doc_mask]
            dl_vals = self._doc_lengths[doc_mask]
            numerator = tf_vals * (k1 + 1)
            denominator = tf_vals + k1 * (1 - b + b * dl_vals / self._avg_dl)
            bm25_partial = self._idf[term_idx] * numerator / denominator * q_freq
            scores[doc_mask] += bm25_partial
        return scores

    def threshold(self, vectors: npt.NDArray, threshold: float, max_k: int) -> QueryResult:
        """Threshold the backend, returning results with BM25 score >= threshold."""
        results = self.query(vectors, max_k)
        out: QueryResult = []
        for indices, scores in results:
            mask = scores >= threshold
            out.append((indices[mask], scores[mask]))
        return out

    def insert(self, vectors: npt.NDArray) -> None:
        """Insert term-frequency vectors into the backend."""
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        self._tf_matrix = np.vstack([self._tf_matrix, vectors])
        new_lengths = vectors.sum(axis=1)
        self._doc_lengths = np.concatenate([self._doc_lengths, new_lengths])
        n_docs = len(self)
        self._avg_dl = float(self._doc_lengths.mean())
        self._df = np.count_nonzero(self._tf_matrix, axis=0).astype(np.float64)
        self._idf = self._compute_idf(n_docs)
        self.arguments.dim = self._tf_matrix.shape[1]

    def delete(self, indices: list[int]) -> None:
        """Delete documents by index from the backend."""
        self._tf_matrix = np.delete(self._tf_matrix, indices, axis=0)
        self._doc_lengths = np.delete(self._doc_lengths, indices)
        if len(self) > 0:
            self._avg_dl = float(self._doc_lengths.mean())
        else:
            self._avg_dl = 0.0
        self._df = np.count_nonzero(self._tf_matrix, axis=0).astype(np.float64)
        self._idf = self._compute_idf(len(self))
        self.arguments.dim = self._tf_matrix.shape[1] if self._tf_matrix.ndim == 2 else 0

    @classmethod
    def load(cls: type[BM25Backend], path: Path) -> BM25Backend:
        """Load a BM25Backend from a directory."""
        arguments = BM25Args.load(path / "arguments.json")
        tf_path = path / "tf_matrix.npy"
        tf_matrix = np.load(tf_path)
        meta_path = path / "bm25_meta.json"
        with open(meta_path) as f:
            meta = json.load(f)
        doc_lengths = np.array(meta["doc_lengths"], dtype=np.float64)
        avg_dl = float(meta["avg_dl"])
        df = np.array(meta["df"], dtype=np.float64)
        idf = np.array(meta["idf"], dtype=np.float64)
        return cls(tf_matrix=tf_matrix, arguments=arguments, doc_lengths=doc_lengths, avg_dl=avg_dl, df=df, idf=idf)

    def save(self, path: Path) -> None:
        """Save the BM25Backend to a directory."""
        path.mkdir(parents=True, exist_ok=True)
        self.arguments.dump(path / "arguments.json")
        np.save(path / "tf_matrix.npy", self._tf_matrix)
        meta = {
            "doc_lengths": self._doc_lengths.tolist(),
            "avg_dl": self._avg_dl,
            "df": self._df.tolist(),
            "idf": self._idf.tolist(),
        }
        with open(path / "bm25_meta.json", "w") as f:
            json.dump(meta, f)
