"""Independent regional coverage and exact finite-sample bounds."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import numpy as np
from scipy.stats import beta
from .atlas import AtlasNode, atlas_leaves, assign_regions
from .utils import normalize_rows

def cp_lower(successes: int, trials: int, eta: float) -> float:
    if trials < 0 or not 0 <= successes <= trials or not 0 < eta < 1:
        raise ValueError("invalid binomial counts or eta")
    if trials == 0 or successes == 0:
        return 0.0
    return float(beta.ppf(eta, successes, trials - successes + 1))


def cp_upper(failures: int, trials: int, eta: float) -> float:
    if trials < 0 or not 0 <= failures <= trials or not 0 < eta < 1:
        raise ValueError("invalid binomial counts or eta")
    if trials == 0 or failures == trials:
        return 1.0
    return float(beta.ppf(1.0 - eta, failures + 1, trials - failures))

def certify_atlas(
    root: AtlasNode,
    calibration_vectors: np.ndarray,
    calibration_topk: list[np.ndarray],
    *,
    delta_cov: float,
    eta_atlas: float,
) -> list[AtlasNode]:
    """Certify frozen leaves; this function never changes topology or buckets."""
    if not 0 < delta_cov < 1 or not 0 < eta_atlas < 1:
        raise ValueError("invalid certification parameters")
    queries = normalize_rows(calibration_vectors)
    if len(queries) != len(calibration_topk):
        raise ValueError("calibration vectors and labels differ in length")
    leaves = atlas_leaves(root)
    assigned = assign_regions(root, queries)
    grouped={id(leaf):[] for leaf in leaves}
    for topk,target in zip(calibration_topk,assigned):grouped[id(target)].append(topk)
    for leaf in leaves:
        rows = grouped[id(leaf)]
        successes = sum(set(row.tolist()).issubset(leaf.bucket) for row in rows)
        n = len(rows)
        lower = cp_lower(successes, n, eta_atlas / len(leaves))
        leaf.calibration_count = n
        leaf.calibration_successes = successes
        leaf.coverage_lower = lower
        leaf.certified = lower >= 1.0 - delta_cov
    return leaves

@dataclass(frozen=True)
class EndToEndCertificate:
    certified_queries: int
    route_queries: int
    certified_mass_lower: float
    conditional_coverage_lower: float | None
    deployment_coverage_lower: float
    eta_atlas: float
    eta_route: float
    eta_mass: float
    routing_enabled: bool


def assert_disjoint_pools(
    a_str_ids: Iterable[object],
    a_cal_ids: Iterable[object],
    a_route_ids: Iterable[object],
    test_ids: Iterable[object],
) -> None:
    pools = [set(a_str_ids), set(a_cal_ids), set(a_route_ids), set(test_ids)]
    names = ["A_str", "A_cal", "A_route", "test"]
    for i, left in enumerate(pools):
        for j in range(i + 1, len(pools)):
            overlap = left.intersection(pools[j])
            if overlap:
                raise ValueError(f"query pools {names[i]} and {names[j]} overlap")


def end_to_end_certificate(
    *,
    certified_flags: Iterable[bool],
    delta_cov: float,
    delta_route: float,
    eta_atlas: float,
    eta_route: float,
    eta_mass: float,
    routing_enabled: bool = True,
) -> EndToEndCertificate:
    """Combine frozen atlas, route, and certified-query-mass bounds."""
    flags = list(certified_flags)
    if not flags:
        raise ValueError("A_route must contain at least one query")
    if not all(0 < value < 1 for value in (delta_cov, delta_route, eta_atlas, eta_route, eta_mass)):
        raise ValueError("risk and confidence parameters must lie in (0, 1)")
    successes = sum(bool(flag) for flag in flags)
    mass_lower = cp_lower(successes, len(flags), eta_mass)
    enabled = routing_enabled and successes > 0
    conditional = max(0.0, 1.0 - delta_cov - delta_route) if enabled else None
    return EndToEndCertificate(
        certified_queries=successes,
        route_queries=len(flags),
        certified_mass_lower=mass_lower,
        conditional_coverage_lower=conditional,
        deployment_coverage_lower=mass_lower * conditional if conditional is not None else 0.0,
        eta_atlas=eta_atlas,
        eta_route=eta_route,
        eta_mass=eta_mass,
        routing_enabled=enabled,
    )
