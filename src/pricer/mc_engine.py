"""
Monte Carlo engine for correlated GBM path simulation.

Design decisions
----------------
* Equicorrelation structure: a single scalar ρ builds the n×n correlation
  matrix C = (1-ρ)I + ρ·11ᵀ, which is always PSD for ρ ∈ (-1/(n-1), 1).
  Avoids rejection-sampling headaches when sampling three pairwise ρ values
  independently (which can yield non-PSD matrices).

* Date-exact simulation: paths are simulated only at the product's observation
  dates, not at daily steps.  For this product (European barrier, discrete
  autocall observations) the GBM Markov property makes this exact — no
  information is lost by skipping intraperiod steps.  Typical speedup vs.
  252-step-per-year daily simulation: ~30×.

* Common random numbers: callers should pass the same seed for up/down bumps
  in Greek computation to cancel correlated MC noise (variance reduction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass
class PriceResult:
    price: float
    std_error: float
    n_paths: int
    ci_95: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        hw = 1.96 * self.std_error
        self.ci_95 = (self.price - hw, self.price + hw)

    def __repr__(self) -> str:
        lo, hi = self.ci_95
        return (
            f"PriceResult(price={self.price:.6f}, se={self.std_error:.6f}, "
            f"95% CI=[{lo:.6f}, {hi:.6f}], n_paths={self.n_paths})"
        )


class MCEngine:
    """
    Correlated GBM Monte Carlo engine.

    Parameters
    ----------
    n_assets : int
        Number of underlying assets (default 3).
    """

    def __init__(self, n_assets: int = 3) -> None:
        self.n_assets = n_assets

    # ── Internal helpers ──────────────────────────────────────────────────

    def _cholesky(self, rho: float) -> np.ndarray:
        """Cholesky factor L of the equicorrelation matrix (L @ Lᵀ = C)."""
        C = rho * np.ones((self.n_assets, self.n_assets), dtype=np.float64)
        np.fill_diagonal(C, 1.0)
        return np.linalg.cholesky(C)  # shape (n_assets, n_assets)

    # ── Public API ────────────────────────────────────────────────────────

    def simulate_at_dates(
        self,
        spots: np.ndarray,       # (n_assets,) current absolute prices
        vols: np.ndarray,        # (n_assets,) annual log-vol
        rho: float,              # equicorrelation scalar
        rate: float,             # risk-free / OIS rate
        div_yields: np.ndarray,  # (n_assets,) continuous dividend yields
        obs_times: np.ndarray,   # (n_obs,) sorted observation calendar times
        n_paths: int,
        seed: int,
    ) -> np.ndarray:
        """
        Simulate asset paths at exactly the specified observation dates.

        Increments between consecutive observation times are drawn as
        independent correlated normal random variables and accumulated as
        log-price increments (exact GBM discretisation over any Δt).

        Returns
        -------
        paths : np.ndarray, shape (n_paths, n_obs, n_assets)
            Absolute asset prices at each observation date.
        """
        obs_times = np.asarray(obs_times, dtype=np.float64)
        n_obs = len(obs_times)

        L = self._cholesky(rho)
        rng = np.random.default_rng(seed)

        log_S = np.zeros((n_paths, self.n_assets), dtype=np.float64)
        paths = np.empty((n_paths, n_obs, self.n_assets), dtype=np.float64)

        t_prev = 0.0
        for k in range(n_obs):
            dt = obs_times[k] - t_prev
            drift = (rate - div_yields - 0.5 * vols ** 2) * dt        # (n_assets,)
            vol_sqrt_dt = vols * np.sqrt(dt)                           # (n_assets,)

            Z = rng.standard_normal((n_paths, self.n_assets))
            Z_corr = Z @ L.T                                           # (n_paths, n_assets)

            log_S += drift + vol_sqrt_dt * Z_corr
            paths[:, k, :] = spots * np.exp(log_S)
            t_prev = obs_times[k]

        return paths

    def price(
        self,
        spots: np.ndarray,
        vols: np.ndarray,
        rho: float,
        rate: float,
        div_yields: np.ndarray,
        obs_times: np.ndarray,
        payoff_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
        n_paths: int = 10_000,
        seed: int = 42,
        K: np.ndarray | None = None,
    ) -> PriceResult:
        """
        Full MC pricing call: simulate → apply payoff → return statistics.

        Parameters
        ----------
        payoff_fn : callable
            Signature: ``(paths, K, rate) -> np.ndarray`` of shape (n_paths,).
            ``K`` is the inception-spot / strike vector (shape n_assets).
        K : array-like, optional
            Inception spots (strikes).  Defaults to ones (normalised world).
        """
        if K is None:
            K = np.ones(self.n_assets, dtype=np.float64)
        paths = self.simulate_at_dates(
            spots, vols, rho, rate, div_yields, obs_times, n_paths, seed
        )
        payoffs = payoff_fn(paths, K, rate)
        p = float(payoffs.mean())
        se = float(payoffs.std() / np.sqrt(n_paths))
        return PriceResult(price=p, std_error=se, n_paths=n_paths)

    def convergence_diagnostics(
        self,
        spots: np.ndarray,
        vols: np.ndarray,
        rho: float,
        rate: float,
        div_yields: np.ndarray,
        obs_times: np.ndarray,
        payoff_fn: Callable,
        path_counts: Sequence[int],
        seed: int = 42,
        K: np.ndarray | None = None,
    ) -> list[PriceResult]:
        """
        Price at increasing path counts to characterise MC convergence.

        Returns a list of PriceResult (one per path count) suitable for
        plotting price ± 95% CI vs. √n convergence curves.
        """
        return [
            self.price(
                spots, vols, rho, rate, div_yields, obs_times, payoff_fn,
                n_paths=n, seed=seed, K=K,
            )
            for n in path_counts
        ]
