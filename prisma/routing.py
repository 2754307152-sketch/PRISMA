"""Release-aware routing and held-out deployment calibration."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterable
import numpy as np
from .atlas import AtlasNode, assign_region, atlas_leaves
from .utils import angular_distance, decode_release, encode_release, normalize_rows
from .privacy import PrivacyOperatingPoint, gaussian_release
from .certification import cp_upper

@dataclass(frozen=True)
class RoutingConfig:
    h: int
    p: int

    def __post_init__(self) -> None:
        if self.h < 1 or self.p < 1 or self.p > self.h:
            raise ValueError("require 1 <= P <= H")


def profile_radii(
    root: AtlasNode,
    structure_vectors: np.ndarray,
    operating_point: PrivacyOperatingPoint,
    gamma: float,
    *,
    seed: int = 0,
) -> dict[str, float]:
    if not 0 < gamma < 1:
        raise ValueError("gamma must be in (0, 1)")
    x = normalize_rows(structure_vectors)
    leaves = [leaf for leaf in atlas_leaves(root) if leaf.certified]
    groups: dict[str, list[np.ndarray]] = {leaf.node_id: [] for leaf in leaves}
    by_id = {leaf.node_id: leaf for leaf in leaves}
    for query in x:
        leaf = assign_region(root, query)
        if leaf.certified:
            groups[leaf.node_id].append(query)
    profiles: dict[str, float] = {}
    rng = np.random.default_rng(seed)
    for node_id, vectors in groups.items():
        if not vectors:
            continue
        radii = []
        for query in vectors:
            released = gaussian_release(query, operating_point, rng)
            radii.append(float(angular_distance(released, by_id[node_id].representative)))
        profiles[node_id] = float(np.quantile(radii, gamma, method="higher"))
    return profiles


def route(
    released_query: np.ndarray,
    leaves: list[AtlasNode],
    radii: dict[str, float],
    config: RoutingConfig,
    representative_search: Callable[[np.ndarray, int], list[AtlasNode]] | None = None,
) -> list[AtlasNode]:
    if not leaves or config.h > len(leaves) or config.p > min(config.h, len(leaves)):
        raise ValueError("H/P exceed the available certified leaves")
    y = normalize_rows(np.asarray(released_query).reshape(1, -1))[0]
    if representative_search is None:
        # Exact representative search is the deterministic reference backend.
        shortlist = sorted(
            leaves,
            key=lambda leaf: (float(angular_distance(y, leaf.representative)), leaf.node_id),
        )[: config.h]
    else:
        shortlist = representative_search(y, config.h)
        valid_ids = {leaf.node_id for leaf in leaves}
        if (
            len(shortlist) != config.h
            or len({leaf.node_id for leaf in shortlist}) != config.h
            or any(leaf.node_id not in valid_ids for leaf in shortlist)
        ):
            raise ValueError("representative ANN must return exactly H distinct certified leaves")
    if config.h == 1:
        # P=1 is forced by RoutingConfig. Scoring the only valid shortlisted
        # region cannot change activation; retain the ANN decision directly.
        return shortlist
    scored = sorted(
        shortlist,
        key=lambda leaf: (
            float(angular_distance(y, leaf.representative)) - radii[leaf.node_id],
            leaf.node_id,
        ),
    )
    return scored[: config.p]


def calibrate_routing(
    root: AtlasNode,
    route_vectors: np.ndarray,
    operating_point: PrivacyOperatingPoint,
    radii: dict[str, float],
    candidates: Iterable[RoutingConfig],
    *,
    fixed_response_budget: int,
    direct_reserve: int,
    bucket_size: int,
    eta_route: float,
    delta_route: float,
    seed: int = 0,
    cost_order: Iterable[RoutingConfig] | None = None,
    representative_search: Callable[[np.ndarray, int], list[AtlasNode]] | None = None,
) -> tuple[RoutingConfig | None, dict[RoutingConfig, float]]:
    """Calibrate frozen candidates; cost ordering must be supplied/frozen first."""
    leaves = [leaf for leaf in atlas_leaves(root) if leaf.certified]
    candidate_list = list(candidates)
    if not 0 < eta_route < 1 or not 0 < delta_route < 1:
        raise ValueError("invalid routing risk parameters")
    pmax = (fixed_response_budget - direct_reserve) // bucket_size
    if not candidate_list or pmax < 1:
        return None, {}
    invalid = [c for c in candidate_list if c.p > min(c.h, pmax) or c.h > len(leaves)]
    if invalid:
        raise ValueError(
            "candidate configurations violate frozen budget/leaf constraints: "
            f"invalid={invalid}, certified_leaves={len(leaves)}, pmax={pmax}"
        )
    order = list(cost_order) if cost_order is not None else sorted(
        candidate_list, key=lambda c: (c.p, c.h)
    )
    if len(set(candidate_list)) != len(candidate_list) or set(order) != set(candidate_list) or len(order) != len(candidate_list):
        raise ValueError("cost_order must contain each candidate exactly once")

    x = normalize_rows(route_vectors)
    assigned = [assign_region(root, query) for query in x]
    rows = [(q, leaf) for q, leaf in zip(x, assigned) if leaf.certified]
    rng = np.random.default_rng(seed)
    releases = [
        decode_release(encode_release(gaussian_release(q, operating_point, rng), len(q)), len(q))
        for q, _ in rows
    ]
    risks: dict[RoutingConfig, float] = {}
    for config in candidate_list:
        failures = 0
        for (_, source), released in zip(rows, releases):
            if source not in route(released, leaves, radii, config, representative_search):
                failures += 1
        risks[config] = cp_upper(failures, len(rows), eta_route / len(candidate_list))
    for config in order:
        if risks[config] <= delta_route:
            return config, risks
    return None, risks
