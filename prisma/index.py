"""Frozen public HNSW indexes and cardinality-aware ANN adapters."""
from __future__ import annotations
from typing import Any
import numpy as np
from .atlas import AtlasNode
from .utils import normalize_rows

class CachedHNSWCorpusIndex:
    def __init__(self, index, corpus_size, buckets, *, full_depth, filtered_depth):
        import faiss
        if not isinstance(corpus_size, int) or corpus_size < 1 or index.ntotal != corpus_size:
            raise ValueError("frozen ANN corpus size mismatch")
        if any(not isinstance(v, int) or v < 1 for v in (full_depth, filtered_depth)):
            raise ValueError("fixed HNSW search efforts must be positive integers")
        self.index, self.corpus_size = index, corpus_size
        self.full_params = faiss.SearchParametersHNSW()
        self.full_params.efSearch = full_depth
        self.full_params.bounded_queue = True
        self.full_params.check_relative_distance = True
        self.filters = {}
        for bucket in buckets:
            key = tuple(bucket)
            excluded_set = set(map(int, bucket))
            if len(excluded_set) != len(key):
                raise ValueError("cached public buckets must contain distinct records")
            excluded = np.asarray(list(excluded_set), dtype=np.int64)
            if np.any(excluded < 0) or np.any(excluded >= corpus_size):
                raise ValueError("public bucket IDs exceed the ANN corpus")
            selector = faiss.IDSelectorBatch(excluded)
            allowed = faiss.IDSelectorNot(selector)
            params = faiss.SearchParametersHNSW()
            params.efSearch = filtered_depth
            params.bounded_queue = True
            params.check_relative_distance = True
            params.sel = allowed
            self.filters[key] = (excluded_set, excluded, selector, allowed, params)

    def _query_vector(self, query):
        if self.index.ntotal != self.corpus_size:
            raise RuntimeError("public index changed; rebuild the frozen selector cache")
        return normalize_rows(np.asarray(query, dtype=np.float32).reshape(1, -1))

    def search(self, query, count):
        if not 1 <= count <= self.corpus_size:
            raise ValueError("invalid corpus ANN count")
        _, indices = self.index.search(self._query_vector(query), count, params=self.full_params)
        result = indices[0].tolist()
        if min(result) < 0 or len(result) != count or len(set(result)) != count:
            raise RuntimeError("HNSW did not return the fixed number of distinct records")
        return result

    def search_filtered(self, query, count, excluded_ids):
        key = tuple(excluded_ids)
        if key not in self.filters:
            raise ValueError("public bucket changed; explicitly rebuild the selector cache")
        excluded, _, _, _, params = self.filters[key]
        if not 1 <= count <= self.corpus_size - len(excluded):
            raise ValueError("invalid filtered ANN count")
        _, indices = self.index.search(self._query_vector(query), count, params=params)
        result = indices[0].tolist()
        if min(result) < 0 or len(result) != count or len(set(result)) != count or excluded.intersection(result):
            raise RuntimeError("filtered HNSW did not return the fixed number of allowed records")
        return result

class BudgetAwareHNSWCorpusIndex(CachedHNSWCorpusIndex):
    def __init__(self, index, corpus_size, buckets, *, full_depth=256, filtered_depth=128):
        super().__init__(index, corpus_size, buckets,
                         full_depth=full_depth, filtered_depth=filtered_depth)
        self.full_depth = full_depth
        self.filtered_depth = filtered_depth
        self._budget_params = {}

    def _parameters(self, count, bucket=None):
        import faiss
        key = (count, bucket)
        if key not in self._budget_params:
            p = faiss.SearchParametersHNSW()
            p.efSearch = max(self.full_depth if bucket is None else self.filtered_depth, count)
            p.bounded_queue = True
            p.check_relative_distance = True
            if bucket is not None:
                p.sel = self.filters[bucket][3]
            self._budget_params[key] = p
        return self._budget_params[key]

    def _checked_search(self, query, count, bucket=None):
        excluded = set() if bucket is None else self.filters[bucket][0]
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise ValueError("ANN count must be an integer")
        if not 1 <= count <= self.corpus_size - len(excluded):
            raise ValueError("invalid corpus or filtered ANN count")
        values = self._query_vector(query)
        if values.shape != (1, self.index.d) or not np.isfinite(values).all():
            raise ValueError("one finite, dimension-matched query is required")
        _, ids = self.index.search(values, int(count), params=self._parameters(int(count), bucket))
        if ids.shape != (1, count):
            raise RuntimeError("HNSW response shape violates fixed cardinality")
        result = ids[0].tolist()
        if (len(set(result)) != count or min(result) < 0
                or max(result) >= self.corpus_size or excluded.intersection(result)):
            raise RuntimeError("HNSW did not return the fixed number of distinct legal allowed records")
        return result

    def search(self, query, count):
        return self._checked_search(query, count)

    def search_filtered(self, query, count, excluded_ids):
        bucket = tuple(excluded_ids)
        if bucket not in self.filters:
            raise ValueError("public bucket changed; explicitly rebuild the selector cache")
        return self._checked_search(query, count, bucket)


class FullANNOnlyView:
    """Select the existing general full-ANN merge path without changing routing."""
    def __init__(self, ann):
        self.ann = ann

    def search(self, query, count):
        return self.ann.search(query, count)

class FaissHNSWRepresentativeIndex:
    """Optional FAISS HNSW adapter with stable ID-to-leaf mapping."""

    def __init__(
        self,
        leaves: list[AtlasNode],
        *,
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        if not leaves:
            raise ValueError("at least one certified representative is required")
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("install faiss-cpu to use the HNSW adapter") from exc
        self.leaves = list(leaves)
        vectors = normalize_rows(np.stack([leaf.representative for leaf in leaves])).astype(
            np.float32
        )
        self.index: Any = faiss.IndexHNSWFlat(vectors.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        self.index.add(vectors)

    def search(self, query: np.ndarray, count: int) -> list[AtlasNode]:
        if not 1 <= count <= len(self.leaves):
            raise ValueError("shortlist count exceeds representative index")
        vector = normalize_rows(np.asarray(query, dtype=np.float32).reshape(1, -1))
        import faiss
        params=faiss.SearchParametersHNSW()
        # Each calibrated H has a fixed search effort. Very shallow serving
        # settings must still permit the requested number of representatives.
        params.efSearch=max(int(self.index.hnsw.efSearch),count)
        params.bounded_queue=True
        _, indices = self.index.search(vector, count, params=params)
        found = [int(idx) for idx in indices[0] if idx >= 0]
        if len(found) != count or len(set(found)) != count:
            raise RuntimeError("FAISS did not return H distinct representative IDs")
        return [self.leaves[idx] for idx in found]

    def search_indices_batch(self, queries: np.ndarray, count: int) -> np.ndarray:
        """Batch the same fixed HNSW search for offline public profiling."""
        if not 1 <= count <= len(self.leaves):
            raise ValueError("shortlist count exceeds representative index")
        import faiss
        vectors = normalize_rows(np.asarray(queries, dtype=np.float32))
        params = faiss.SearchParametersHNSW()
        params.efSearch = max(int(self.index.hnsw.efSearch), count)
        params.bounded_queue = True
        _, indices = self.index.search(vectors, count, params=params)
        if np.any(indices < 0) or np.any(np.diff(np.sort(indices,axis=1),axis=1)==0):
            raise RuntimeError("FAISS did not return H distinct representative IDs")
        return indices


def build_corpus_hnsw(corpus, *, m=32, ef_construction=200, ef_search=256):
    """Build the scalar-quantized HNSW branch used in the frozen experiments."""
    import faiss
    data = normalize_rows(corpus).astype(np.float32)
    index = faiss.IndexHNSWSQ(data.shape[1], faiss.ScalarQuantizer.QT_8bit, m, faiss.METRIC_INNER_PRODUCT)
    index.train(data)
    index.hnsw.efConstruction = int(ef_construction)
    index.hnsw.efSearch = int(max(ef_search, 1))
    index.add(data)
    return index
