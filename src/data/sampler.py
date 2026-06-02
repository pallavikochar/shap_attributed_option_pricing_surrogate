"""
Input space sampler for the autocallable surrogate dataset.

Sampling choices (all documented in config.yaml):
  - Latin Hypercube Sampling (LHS) via scipy.stats.qmc.LatinHypercube.
    LHS guarantees that every marginal dimension is stratified, giving
    better space coverage than pure uniform random sampling at the same
    sample count.  This is important for learning a surrogate over a
    12-dimensional input space.
  - All 12 features are drawn independently (no dependence structure
    beyond what is imposed by the equicorrelation product design).
  - The observation schedule (TTM) is discrete in spirit (multiples of
    0.25) but we sample it continuously on [0.25, 2.0] and round to the
    nearest quarter when computing obs_times inside the pricer — this
    provides richer coverage along the TTM dimension than discrete choices.

Feature order (canonical, matches model/greeks throughout):
    [spot1, spot2, spot3, vol1, vol2, vol3, rho, rate, div1, div2, div3, ttm]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats.qmc import LatinHypercube, scale


FEATURE_NAMES: list[str] = [
    "spot1", "spot2", "spot3",
    "vol1",  "vol2",  "vol3",
    "rho",
    "rate",
    "div1", "div2", "div3",
    "ttm",
]

N_FEATURES = len(FEATURE_NAMES)  # 12


@dataclass(frozen=True)
class SamplingBounds:
    """Lower and upper bounds for each of the 12 input features."""
    spot_low:  float = 0.70
    spot_high: float = 1.40
    vol_low:   float = 0.15
    vol_high:  float = 0.60
    rho_low:   float = 0.10
    rho_high:  float = 0.95
    rate_low:  float = 0.02
    rate_high: float = 0.07
    div_low:   float = 0.00
    div_high:  float = 0.03
    ttm_low:   float = 0.25
    ttm_high:  float = 2.00

    @property
    def l_bounds(self) -> list[float]:
        return [
            self.spot_low,  self.spot_low,  self.spot_low,
            self.vol_low,   self.vol_low,   self.vol_low,
            self.rho_low,
            self.rate_low,
            self.div_low,   self.div_low,   self.div_low,
            self.ttm_low,
        ]

    @property
    def u_bounds(self) -> list[float]:
        return [
            self.spot_high, self.spot_high, self.spot_high,
            self.vol_high,  self.vol_high,  self.vol_high,
            self.rho_high,
            self.rate_high,
            self.div_high,  self.div_high,  self.div_high,
            self.ttm_high,
        ]


def sample_inputs(
    n_samples: int,
    seed: int,
    bounds: SamplingBounds | None = None,
) -> np.ndarray:
    """
    Draw n_samples inputs via LHS, returned as shape (n_samples, 12).

    Column ordering: [spot1..3, vol1..3, rho, rate, div1..3, ttm].
    """
    if bounds is None:
        bounds = SamplingBounds()

    sampler = LatinHypercube(d=N_FEATURES, seed=seed)
    unit_samples = sampler.random(n=n_samples)          # (n_samples, 12) in [0,1]
    return scale(unit_samples, bounds.l_bounds, bounds.u_bounds)  # rescale


def sample_stress_deep_barrier(
    n_samples: int,
    seed: int,
    moneyness_high: float = 0.60,
) -> np.ndarray:
    """
    Stress slice: all spots constrained to [0.50, moneyness_high] (near/below barrier).
    Other features drawn from full ranges.
    """
    bounds = SamplingBounds(spot_low=0.50, spot_high=moneyness_high)
    return sample_inputs(n_samples, seed, bounds)


def sample_stress_high_correlation(
    n_samples: int,
    seed: int,
    correlation_low: float = 0.85,
) -> np.ndarray:
    """
    Stress slice: equicorrelation constrained to [correlation_low, 0.95].
    """
    bounds = SamplingBounds(rho_low=correlation_low)
    return sample_inputs(n_samples, seed, bounds)


def unpack_row(row: np.ndarray) -> dict:
    """
    Split a single (12,) feature row into named components for the pricer.

    Returns dict with keys: spots, vols, rho, rate, div_yields, T.
    """
    return {
        "spots":      row[0:3].copy(),
        "vols":       row[3:6].copy(),
        "rho":        float(row[6]),
        "rate":       float(row[7]),
        "div_yields": row[8:11].copy(),
        "T":          float(row[11]),
    }
