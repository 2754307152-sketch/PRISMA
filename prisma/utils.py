"""Deterministic spherical geometry helpers."""

from __future__ import annotations

import numpy as np


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("vectors must be a finite 2-D array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero vectors cannot be normalized")
    return values / norms


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    return normalize_rows(np.asarray(vector, dtype=np.float64).reshape(1, -1))[0]


def angular_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray | float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    cosine = np.clip(left @ right.T, -1.0, 1.0)
    result = np.arccos(cosine)
    return float(result) if result.ndim == 0 else result


def stable_topk(scores: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    """Descending score, then ascending stringified ID for deterministic ties."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    ordered = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), str(ids[i])))
    return np.asarray(ids, dtype=object)[ordered[:k]]


def encode_release(released_query, dimension):
    value = np.asarray(released_query)
    if value.shape != (dimension,) or not np.isfinite(value).all() or np.linalg.norm(value) == 0:
        raise ValueError("one finite nonzero released query of the fixed dimension required")
    encoded = value.astype("<f4").tobytes()
    decoded = np.frombuffer(encoded, dtype="<f4")
    if not np.isfinite(decoded).all() or not np.any(decoded):
        raise ValueError("release cannot be represented in the frozen float32 encoding")
    return encoded


def decode_release(payload, dimension):
    if len(payload) != 4 * dimension:
        raise ValueError("private release payload has the wrong fixed length")
    value = np.frombuffer(payload, dtype="<f4").copy()
    if not np.isfinite(value).all() or not np.any(value):
        raise ValueError("invalid finite private release")
    return value
