"""Frozen experimental Atlas construction, with independent certification elsewhere."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from .utils import normalize_rows, normalize_vector

@dataclass(frozen=True)
class AtlasConfig:
    """Public parameters for spherical construction and coverage refinement."""

    k: int = 10
    bucket_size: int = 1344
    initial_regions: int = 5
    delta_fit: float = 0.1
    min_split_support: int = 64
    seed: int = 0

    def __post_init__(self):
        if not 1 <= self.k < self.bucket_size:
            raise ValueError("require 1 <= k < B")
        if self.initial_regions < 1 or self.min_split_support < 1:
            raise ValueError("region count and split support must be positive")
        if not 0 <= self.delta_fit < 1:
            raise ValueError("delta_fit must be in [0, 1)")


@dataclass
class AtlasNode:
    node_id: str
    representative: np.ndarray
    bucket: tuple[Any, ...] = ()
    children: tuple["AtlasNode", ...] | None = None
    structure_indices: tuple[int, ...] = ()
    structure_count: int = 0
    structural_coverage: float = 0.0
    calibration_count: int = 0
    calibration_successes: int = 0
    coverage_lower: float = 0.0
    certified: bool = False

    @property
    def is_leaf(self) -> bool:
        return self.children is None


def _nearest_child_indices(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    # Stable argmax makes equal-distance assignment deterministic.
    return np.argmax(x @ centers.T, axis=1)


def _spherical_kmeans(
    x: np.ndarray, clusters: int, seed: int, *, iterations: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    if len(x) < clusters:
        raise ValueError("not enough observations for requested clusters")
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), size=clusters, replace=False)].copy()
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(iterations):
        updated = _nearest_child_indices(x, centers)
        if np.array_equal(updated, labels) and _ > 0:
            break
        labels = updated
        for j in range(clusters):
            members = x[labels == j]
            if len(members) and np.any(members.sum(axis=0)):
                centers[j] = normalize_vector(members.mean(axis=0))
            else:
                centers[j] = x[rng.integers(len(x))]
    labels = _nearest_child_indices(x, centers)
    return labels, centers


def _bucket(
    query_topk: list[np.ndarray], indices: np.ndarray, corpus_size: int,
    center: np.ndarray, corpus: np.ndarray, bucket_size: int
) -> tuple[Any, ...]:
    counts: dict[int, int] = {}
    for index in indices:
        for item in query_topk[int(index)]:
            key = int(item)
            if not 0 <= key < corpus_size:
                raise ValueError("plaintext top-k index is outside the corpus")
            counts[key] = counts.get(key, 0) + 1
    selected = sorted(counts, key=lambda item: (-counts[item], item))[:bucket_size]
    chosen = set(selected)
    if len(selected) < bucket_size:
        backfill_order = np.argsort(-(corpus @ center), kind="stable")
        for idx in backfill_order:
            item = int(idx)
            if item not in chosen:
                selected.append(item)
                chosen.add(item)
                if len(selected) == bucket_size:
                    break
    if len(selected) < bucket_size:
        raise ValueError("corpus must contain at least bucket_size records")
    return tuple(selected)


def atlas_leaves(root: AtlasNode) -> list[AtlasNode]:
    if root.is_leaf:
        return [root]
    return [leaf for child in root.children or () for leaf in atlas_leaves(child)]


def assign_region(root: AtlasNode, query: np.ndarray) -> AtlasNode:
    direction = normalize_vector(query)
    node = root
    while node.children is not None:
        child_centers = np.stack([child.representative for child in node.children])
        node = node.children[int(_nearest_child_indices(direction[None, :], child_centers)[0])]
    return node


def assign_regions(root:AtlasNode,queries:np.ndarray)->list[AtlasNode]:
    """Batch the frozen hierarchical assignment; preserve scalar near ties."""
    raw=np.asarray(queries);values=normalize_rows(raw);output=[None]*len(values)
    pending=[(root,np.arange(len(values)))]
    while pending:
        node,indices=pending.pop()
        if not len(indices):continue
        if node.children is None:
            for i in indices:output[int(i)]=node
            continue
        centers=np.stack([child.representative for child in node.children]);scores=values[indices]@centers.T
        chosen=np.argmax(scores,axis=1);ambiguous=np.zeros(len(indices),dtype=bool)
        if len(centers)>1:
            top=np.partition(scores,-2,axis=1)[:,-2:];ambiguous=(np.max(top,axis=1)-np.min(top,axis=1))<=1e-12
            for i in indices[ambiguous]:output[int(i)]=assign_region(root,raw[int(i)])
        for j,child in enumerate(node.children):pending.append((child,indices[(chosen==j)&~ambiguous]))
    assert all(node is not None for node in output)
    return output

def build_atlas(
    structure_vectors: np.ndarray,
    structure_topk: list[np.ndarray],
    corpus_vectors: np.ndarray,
    record_ids: np.ndarray,
    config: AtlasConfig,
) -> AtlasNode:
    """Build the frozen tree using the public structure pool."""
    x = normalize_rows(structure_vectors)
    corpus = normalize_rows(corpus_vectors)
    if len(x) != len(structure_topk) or x.shape[1] != corpus.shape[1]:
        raise ValueError("inconsistent structure queries, labels or dimensions")
    if not np.array_equal(record_ids, np.arange(len(corpus))):
        raise ValueError("record IDs must be zero-based corpus row indices")
    if len(corpus) < config.bucket_size:
        raise ValueError("corpus smaller than fixed bucket size")
    for row in structure_topk:
        ids = np.asarray(row)
        if (ids.shape != (config.k,) or not np.issubdtype(ids.dtype, np.integer)
                or len(set(ids.tolist())) != config.k
                or ids.min() < 0 or ids.max() >= len(corpus)):
            raise ValueError("each label must contain k distinct corpus row IDs")

    labels, centers = _spherical_kmeans(x, config.initial_regions, config.seed)
    if len(np.unique(labels)) != config.initial_regions:
        raise ValueError("spherical initialization did not form M0 nonempty regions")
    root = AtlasNode("root", x[0])  # Assignment compares the root's children.

    def refine(node_id, indices, center, depth):
        center = normalize_vector(center)
        bucket = _bucket(structure_topk, indices, len(corpus), center, corpus, config.bucket_size)
        bucket_ids = set(bucket)
        covered = sum(bucket_ids.issuperset(structure_topk[i]) for i in indices)
        leaf = AtlasNode(
            node_id, center, bucket=bucket, structure_indices=tuple(map(int, indices)),
            structure_count=len(indices), structural_coverage=covered / len(indices),
        )
        if leaf.structural_coverage >= 1 - config.delta_fit or len(indices) < 2 * config.min_split_support:
            return leaf
        local_seed = config.seed + 104729 * (depth + 1) + int(indices[0])
        local_labels, local_centers = _spherical_kmeans(x[indices], 2, local_seed)
        parts = [indices[local_labels == i] for i in range(2)]
        if any(len(part) < config.min_split_support for part in parts):
            return leaf
        return AtlasNode(
            node_id, center,
            children=tuple(refine(f"{node_id}.{i}", part, local_centers[i], depth + 1)
                           for i, part in enumerate(parts)),
            structure_count=len(indices), structural_coverage=leaf.structural_coverage,
        )

    root.children = tuple(
        refine(f"r{i}", np.flatnonzero(labels == i), center, 0)
        for i, center in enumerate(centers)
    )
    return root
