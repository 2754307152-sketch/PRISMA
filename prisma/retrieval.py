"""Server-only fixed-budget bucket selection and ANN completion."""
from __future__ import annotations
from collections.abc import Sequence
from typing import Any, Callable
import numpy as np
from .atlas import atlas_leaves
from .routing import RoutingConfig, route
from .utils import decode_release

def filtered_ann_fill(
    direct_ann_ranked: Sequence[Any],
    atlas_candidates: Sequence[Any],
    *,
    fill_count: int,
) -> list[Any]:
    """Return the first ``fill_count`` ANN records outside the atlas set.

    The paper's single-bucket fast path is equivalent to querying ANN on the
    corpus with the routed atlas records removed.  An ANN adapter can use a
    filtered index directly; this pure helper provides the reference behavior
    for a full-budget ranked ANN response.
    """
    if fill_count < 0:
        raise ValueError("fill_count must be non-negative")
    if fill_count == 0:
        return []
    atlas_ids = set(atlas_candidates)
    if len(atlas_ids) != len(atlas_candidates):
        raise ValueError("atlas candidates must be distinct")
    fill: list[Any] = []
    seen: set[Any] = set()
    for record_id in direct_ann_ranked:
        if record_id in atlas_ids or record_id in seen:
            continue
        seen.add(record_id)
        fill.append(record_id)
        if len(fill) == fill_count:
            break
    if len(fill) != fill_count:
        raise ValueError("ANN response does not contain enough non-atlas records")
    return fill


def fixed_budget_merge(
    routed_buckets: Sequence[Sequence[Any]],
    direct_ann_ranked: Sequence[Any],
    *,
    fixed_response_budget: int,
    direct_reserve: int,
) -> list[Any]:
    if fixed_response_budget < 1 or not 0 <= direct_reserve <= fixed_response_budget:
        raise ValueError("invalid response budget")
    atlas: list[Any] = []
    seen: set[Any] = set()
    for bucket in routed_buckets:
        for record_id in bucket:
            if record_id not in seen:
                seen.add(record_id)
                atlas.append(record_id)
    if len(atlas) > fixed_response_budget - direct_reserve:
        raise ValueError("unique routed atlas candidates exceed the reserved budget")
    if len(set(direct_ann_ranked)) != len(direct_ann_ranked):
        raise ValueError("direct ANN list must contain distinct IDs")
    merged = list(atlas)
    for record_id in direct_ann_ranked:
        if record_id not in seen:
            seen.add(record_id)
            merged.append(record_id)
        if len(merged) == fixed_response_budget:
            break
    if len(merged) != fixed_response_budget:
        raise ValueError("not enough distinct candidates to fill the fixed response")
    return merged

class FrozenBucketServer:
    """Serve frozen complete buckets or full ANN without changing wire budgets."""

    def __init__(self, root, radii, config: RoutingConfig | None, ann, *,
                 fixed_response_budget, direct_reserve, representative_search: Callable | None = None):
        if fixed_response_budget < 1 or not 0 <= direct_reserve <= fixed_response_budget:
            raise ValueError("invalid fixed response budget")
        self.root, self.radii, self.config, self.ann = root, radii, config, ann
        self.fixed_response_budget, self.direct_reserve = fixed_response_budget, direct_reserve
        self.representative_search = representative_search
        self.certified = [leaf for leaf in atlas_leaves(root) if leaf.certified]
        self.buckets = {leaf.node_id: tuple(leaf.bucket) for leaf in self.certified}
        self.bucket_sets = {key: set(bucket) for key, bucket in self.buckets.items()}
        if any(len(self.bucket_sets[key]) != len(bucket) for key, bucket in self.buckets.items()):
            raise ValueError("frozen public buckets must contain distinct records")
        if config is not None:
            if config.h > len(self.certified):
                raise ValueError("routing H exceeds certified leaf count")
            if config.p * max(map(len, self.buckets.values()), default=0) > fixed_response_budget - direct_reserve:
                raise ValueError("routed buckets exceed the frozen budget")

    def select(self, released_query):
        if self.config is None or not self.certified:
            return []
        return route(released_query, self.certified, self.radii, self.config, self.representative_search)

    def retrieve_with_details(self, released_query):
        routed = self.select(released_query)
        buckets = [self.buckets[leaf.node_id] for leaf in routed]
        filtered = getattr(self.ann, "search_filtered", None)
        fast = len(buckets) == 1 and callable(filtered) and self.direct_reserve > 0 and len(buckets[0]) == self.fixed_response_budget - self.direct_reserve
        if fast:
            direct = list(filtered(released_query, self.direct_reserve, buckets[0]))
            blocked = self.bucket_sets[routed[0].node_id]
            if len(direct) != self.direct_reserve or len(set(direct)) != self.direct_reserve or blocked.intersection(direct):
                raise ValueError("filtered ANN violates reserved count or public exclusion")
            response = list(buckets[0]) + direct
        else:
            direct = list(self.ann.search(released_query, self.fixed_response_budget))
            if len(direct) != self.fixed_response_budget:
                raise ValueError("full ANN must return exactly K distinct records")
            response = fixed_budget_merge(buckets, direct, fixed_response_budget=self.fixed_response_budget, direct_reserve=self.direct_reserve)
        return response, routed, self.direct_reserve if fast else self.fixed_response_budget

    def retrieve(self, released_query):
        return self.retrieve_with_details(released_query)[0]


class CandidateEndpoint:
    """Accept one fixed-length release and return K candidate IDs and vectors."""

    def __init__(self, service: FrozenBucketServer, corpus: np.ndarray):
        self.service = service
        self.corpus = np.asarray(corpus, dtype="<f4")
        if self.corpus.ndim != 2 or len(self.corpus) < service.fixed_response_budget:
            raise ValueError("invalid server corpus or response budget")

    def __call__(self, frame: bytes) -> tuple[list[int], np.ndarray]:
        released = decode_release(frame, self.corpus.shape[1])
        ids = self.service.retrieve(released)
        if any(not 0 <= record_id < len(self.corpus) for record_id in ids):
            raise ValueError("response contains an invalid corpus ID")
        return ids, self.corpus[ids]
