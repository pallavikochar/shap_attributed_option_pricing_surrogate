"""
Bump-and-revalue Greeks for the worst-of autocallable note.

Method: central finite differences with Common Random Numbers (CRN).
Same seed is used for up/down pricing calls, so path sets differ only
in the bumped parameter — correlated noise cancels and the effective
standard error on the Greek estimate is far lower than from independent
paths.

Feature ordering (matches the NN's 12-input vector throughout the repo):
    [spot1, spot2, spot3, vol1, vol2, vol3, rho, rate, div1, div2, div3, ttm]
    indices 0-2     3-5    6    7     8-10    11

Greeks returned in the same order:
    [delta1..3, vega1..3, cega, rho_rate, div_sens1..3, theta]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_NAMES: list[str] = [
    "spot1", "spot2", "spot3",
    "vol1",  "vol2",  "vol3",
    "rho", "rate",
    "div1", "div2", "div3",
    "ttm",
]

GREEK_NAMES: list[str] = [
    "delta1", "delta2", "delta3",
    "vega1",  "vega2",  "vega3",
    "cega", "rho_rate",
    "div_sens1", "div_sens2", "div_sens3",
    "theta",
]


@dataclass
class Greeks:
    """Container for all first-order sensitivities."""
    delta: np.ndarray     # (n_assets,) ∂P/∂spotᵢ
    vega: np.ndarray      # (n_assets,) ∂P/∂volᵢ
    cega: float           # ∂P/∂ρ  (equicorrelation sensitivity)
    rho_rate: float       # ∂P/∂r
    div_sens: np.ndarray  # (n_assets,) ∂P/∂qᵢ
    theta: float          # ∂P/∂T  (positive = value increases with more time)
    n_assets: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_assets = len(self.delta)

    @property
    def as_array(self) -> np.ndarray:
        """Flat (12,) array in the canonical feature order."""
        return np.concatenate([
            self.delta, self.vega,
            [self.cega], [self.rho_rate],
            self.div_sens, [self.theta],
        ])

    @property
    def names(self) -> list[str]:
        return GREEK_NAMES


class BumpAndRevalue:
    """
    Compute Greeks for the worst-of autocallable via bump-and-revalue.

    Parameters
    ----------
    engine : MCEngine
    payoff : WorstOfAutocall
    bump_rel : float
        Relative bump for spots and vols.  Applied as h = bump_rel × value.
    bump_corr : float
        Absolute bump for equicorrelation ρ.
    bump_rate : float
        Absolute bump for rate and dividend yields (use 1 bp = 0.0001).
    bump_ttm : float
        Absolute bump for TTM (use 1 trading day ≈ 1/252).
    n_paths : int
        MC paths per pricing call (high → lower SE on Greeks).
    seed : int
        Fixed seed ensures CRN between up/down bumps.
    """

    def __init__(
        self,
        engine,
        payoff,
        bump_rel: float = 0.01,
        bump_corr: float = 0.05,
        bump_rate: float = 0.0001,
        bump_ttm: float = 1.0 / 252,
        n_paths: int = 50_000,
        seed: int = 42,
    ) -> None:
        self.engine = engine
        self.payoff = payoff
        self.bump_rel = bump_rel
        self.bump_corr = bump_corr
        self.bump_rate = bump_rate
        self.bump_ttm = bump_ttm
        self.n_paths = n_paths
        self.seed = seed

    def _price(
        self,
        spots: np.ndarray,
        vols: np.ndarray,
        rho: float,
        rate: float,
        div_yields: np.ndarray,
        T: float,
    ) -> float:
        obs_times = self.payoff.make_obs_times(T)
        K = np.ones(self.engine.n_assets, dtype=np.float64)
        result = self.engine.price(
            spots, vols, rho, rate, div_yields, obs_times,
            self.payoff, n_paths=self.n_paths, seed=self.seed, K=K,
        )
        return result.price

    def _central_diff_array(
        self,
        spots: np.ndarray,
        vols: np.ndarray,
        rho: float,
        rate: float,
        div_yields: np.ndarray,
        T: float,
        param: str,
        idx: int,
        h: float,
    ) -> float:
        """Central difference for one element of an array parameter."""
        def _bump(arr: np.ndarray, delta: float) -> np.ndarray:
            a = arr.copy()
            a[idx] += delta
            return a

        args = dict(spots=spots, vols=vols, rho=rho, rate=rate,
                    div_yields=div_yields, T=T)
        up_args = {**args, param: _bump(args[param], +h)}
        dn_args = {**args, param: _bump(args[param], -h)}

        return (self._price(**up_args) - self._price(**dn_args)) / (2 * h)

    def _central_diff_scalar(
        self,
        spots: np.ndarray,
        vols: np.ndarray,
        rho: float,
        rate: float,
        div_yields: np.ndarray,
        T: float,
        param: str,
        h: float,
    ) -> float:
        """Central difference for a scalar parameter."""
        args = dict(spots=spots, vols=vols, rho=rho, rate=rate,
                    div_yields=div_yields, T=T)
        up_args = {**args, param: args[param] + h}
        dn_args = {**args, param: args[param] - h}
        return (self._price(**up_args) - self._price(**dn_args)) / (2 * h)

    def compute(
        self,
        spots: np.ndarray,
        vols: np.ndarray,
        rho: float,
        rate: float,
        div_yields: np.ndarray,
        T: float,
    ) -> Greeks:
        """
        Compute all 12 first-order Greeks at the given market inputs.

        Uses 2 pricing calls per scalar Greek and 2n calls for n-vector
        Greeks (delta, vega, div_sens — 6 each = 12 pricing calls total,
        plus 3 scalar Greeks × 2 = 6, plus theta × 2 = 2 → 20 calls total).
        """
        n = self.engine.n_assets

        # Delta: relative bump on each spot
        delta = np.array([
            self._central_diff_array(
                spots, vols, rho, rate, div_yields, T,
                "spots", i, self.bump_rel * spots[i],
            )
            for i in range(n)
        ])

        # Vega: relative bump on each vol
        vega = np.array([
            self._central_diff_array(
                spots, vols, rho, rate, div_yields, T,
                "vols", i, self.bump_rel * vols[i],
            )
            for i in range(n)
        ])

        # Cega: absolute bump on equicorrelation; clamp to valid range
        rho_up = min(rho + self.bump_corr, 0.99)
        rho_dn = max(rho - self.bump_corr, 0.01)
        h_eff = (rho_up - rho_dn) / 2.0
        cega = (
            self._price(spots, vols, rho_up, rate, div_yields, T)
            - self._price(spots, vols, rho_dn, rate, div_yields, T)
        ) / (2.0 * h_eff)

        # Rho (rate sensitivity)
        rho_rate = self._central_diff_scalar(
            spots, vols, rho, rate, div_yields, T, "rate", self.bump_rate
        )

        # Dividend yield sensitivity per asset
        div_sens = np.array([
            self._central_diff_array(
                spots, vols, rho, rate, div_yields, T,
                "div_yields", i, self.bump_rate,
            )
            for i in range(n)
        ])

        # Theta: ∂P/∂T.  Clamp TTM lower bound to avoid dropping below
        # the minimum observation date.
        T_up = T + self.bump_ttm
        T_dn = max(T - self.bump_ttm, self.payoff.coupon_freq + 1e-6)
        h_theta = (T_up - T_dn) / 2.0
        theta = (
            self._price(spots, vols, rho, rate, div_yields, T_up)
            - self._price(spots, vols, rho, rate, div_yields, T_dn)
        ) / (2.0 * h_theta)

        return Greeks(
            delta=delta,
            vega=vega,
            cega=float(cega),
            rho_rate=float(rho_rate),
            div_sens=div_sens,
            theta=float(theta),
        )
