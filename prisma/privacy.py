"""Single-release Gaussian privacy mechanism and angular uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import nct

from .utils import normalize_vector


@dataclass(frozen=True)
class PrivacyOperatingPoint:
    alpha: float
    theta0: float
    epsilon: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.alpha, self.theta0, self.epsilon]).all() or self.alpha <= 1 or not 0 < self.theta0 <= np.pi or self.epsilon <= 0:
            raise ValueError("require alpha > 1, 0 < theta0 <= pi, epsilon > 0")

    @property
    def sigma_squared(self) -> float:
        return self.alpha * (1.0 - np.cos(self.theta0)) / self.epsilon

    @property
    def sigma(self) -> float:
        return float(np.sqrt(self.sigma_squared))


def gaussian_release(
    x: np.ndarray,
    operating_point: PrivacyOperatingPoint,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exactly one isotropic Gaussian vector and normalize x + z."""
    source = normalize_vector(x)
    noise = rng.normal(0.0, operating_point.sigma, size=source.shape)
    perturbed = source + noise
    norm = np.linalg.norm(perturbed)
    if norm == 0.0:
        # Do not resample: the event has probability zero under the continuous
        # mechanism, and rejecting would introduce data-dependent sampling.
        raise FloatingPointError("Gaussian release produced an unnormalizable vector")
    return perturbed / norm


def angular_uncertainty_quantile(
    dimension: int,
    operating_point: PrivacyOperatingPoint,
    beta: float,
) -> float:
    """Compute the theoretical angular quantile numerically from public inputs."""
    if dimension < 2 or not 0 < beta < 1:
        raise ValueError("invalid dimension or tail probability")
    # sqrt(df) * cot(angle) = (g + 1/sigma) / sqrt(chi_df**2 / df).
    # This decreases with angle; the lower beta quantile gives the upper radius.
    df = dimension - 1
    t = nct.ppf(beta, df, 1.0 / operating_point.sigma)
    if not np.isfinite(t):
        raise ArithmeticError("angular quantile could not be evaluated")
    return float(np.arctan2(np.sqrt(df), t))
