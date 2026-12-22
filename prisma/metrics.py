"""Evaluation helpers; plaintext truth is never an input to online serving."""
import numpy as np
from .utils import normalize_rows, normalize_vector


def strict_top10_containment(plaintext_top10, candidates):
    """Return whether all ten distinct plaintext neighbors were returned."""
    truth = list(plaintext_top10)
    if len(truth) != 10 or len(set(truth)) != 10:
        raise ValueError("exactly ten distinct plaintext neighbor IDs required")
    return set(truth) <= set(candidates)


def strict_top10_rate(plaintext_top10_rows, candidate_rows):
    """Average complete-neighborhood events over every supplied query."""
    truth, responses = list(plaintext_top10_rows), list(candidate_rows)
    if not truth or len(truth) != len(responses):
        raise ValueError("nonempty matching truth and candidate rows required")
    return float(np.mean([strict_top10_containment(t, c) for t, c in zip(truth, responses)]))


def local_geometry_margin(query, corpus, *, k=10, bucket_size):
    """Compute the angular margin (theta_B - theta_k) / 2."""
    if not 1 <= k < bucket_size <= len(corpus):
        raise ValueError("require 1 <= k < B <= corpus size")
    scores = normalize_rows(corpus) @ normalize_vector(query)
    kth = np.partition(scores, -k)[-k]
    bth = np.partition(scores, -bucket_size)[-bucket_size]
    return float((np.arccos(np.clip(bth, -1, 1)) - np.arccos(np.clip(kth, -1, 1))) / 2)
