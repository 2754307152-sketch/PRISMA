"""Candidate-response-only exact local reranking."""
from __future__ import annotations
import numpy as np
from .privacy import gaussian_release
from .utils import encode_release, normalize_rows, normalize_vector


def rerank_candidates(original_query, candidate_ids, candidate_vectors, *, k=10):
    """Rank the current response by cosine, breaking ties by ascending ID."""
    ids = np.asarray(candidate_ids)
    vectors = np.asarray(candidate_vectors)
    query = np.asarray(original_query)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or len(set(ids.tolist())) != len(ids):
        raise ValueError("distinct integer candidate IDs required")
    if vectors.ndim != 2 or vectors.shape[0] != len(ids) or query.shape != (vectors.shape[1],):
        raise ValueError("one matching vector per received candidate required")
    if not 1 <= k <= len(ids) or not np.isfinite(vectors).all() or not np.isfinite(query).all():
        raise ValueError("invalid candidate response or query")
    scores = normalize_rows(vectors) @ normalize_vector(query)
    order = np.lexsort((ids, -scores))[:k]
    return ids[order].astype(int).tolist()


def client_query(original_query, operating_point, rng, request, *, k=10):
    """Send one private release and locally rank the received candidates."""
    released = gaussian_release(original_query, operating_point, rng)
    candidate_ids, candidate_vectors = request(encode_release(released, len(released)))
    return rerank_candidates(original_query, candidate_ids, candidate_vectors, k=k), candidate_ids
