"""
Worst-of autocallable note payoff evaluator.

Product summary
---------------
* Underlying: worst-of on n_assets (default 3)
* Observation schedule: quarterly (configurable coupon_freq)
* Autocall: if worst-of(Sₜ / K) ≥ autocall_level at any observation,
  the note terminates and pays notional + MEMORY coupon (see below)
* Memory coupon at quarter k (1-indexed): pays k × coupon_rate × coupon_freq
  × notional — the investor receives ALL missed coupons since inception
* Maturity payoff (European barrier):
    worst-of ≥ autocall_level  →  notional + k × (coupon per period) [autocall]
    worst-of ≥ barrier          →  notional                           [soft protection]
    worst-of < barrier          →  notional × worst-of performance    [capital at risk]

Normalisation convention
------------------------
All spots and strikes live in the same normalised unit where K = 1.0 at note
inception.  The input `spots` to the MC engine are therefore current moneyness
values (Sᵢ/Kᵢ).  The payoff receives paths (absolute prices in this normalised
world) and compares them against K = [1, 1, ..., 1] (passed as the `K` argument).
"""

from __future__ import annotations

import numpy as np


def make_obs_times(T: float, coupon_freq: float = 0.25) -> np.ndarray:
    """
    Quarterly observation times from coupon_freq to T (inclusive).

    >>> list(make_obs_times(1.0))
    [0.25, 0.5, 0.75, 1.0]
    """
    n = max(1, round(T / coupon_freq))
    return np.array([round((k + 1) * coupon_freq, 10) for k in range(n)])


class WorstOfAutocall:
    """
    Vectorised worst-of autocallable note payoff.

    Parameters
    ----------
    coupon_rate : float
        Annual coupon rate (e.g. 0.08 = 8% p.a.).
    autocall_level : float
        Autocall trigger as fraction of inception spot (default 1.0).
    barrier : float
        European barrier at maturity as fraction of inception spot (default 0.5).
    coupon_freq : float
        Observation interval in years (0.25 = quarterly).
    notional : float
        Notional (default 1.0).
    """

    def __init__(
        self,
        coupon_rate: float = 0.08,
        autocall_level: float = 1.0,
        barrier: float = 0.5,
        coupon_freq: float = 0.25,
        notional: float = 1.0,
    ) -> None:
        self.coupon_rate = coupon_rate
        self.autocall_level = autocall_level
        self.barrier = barrier
        self.coupon_freq = coupon_freq
        self.notional = notional

    def make_obs_times(self, T: float) -> np.ndarray:
        """Quarterly observation schedule for a note with remaining TTM = T."""
        return make_obs_times(T, self.coupon_freq)

    def __call__(
        self,
        paths: np.ndarray,  # (n_paths, n_obs, n_assets)  absolute prices
        K: np.ndarray,      # (n_assets,)  inception spots / strikes
        rate: float,
    ) -> np.ndarray:
        """
        Compute discounted payoff for each simulated path.

        Parameters
        ----------
        paths : shape (n_paths, n_obs, n_assets)
            Asset price paths AT THE OBSERVATION DATES, in the same units as K.
        K : shape (n_assets,)
            Inception spots (strikes).  In the normalised world K = [1, 1, 1].
        rate : float
            OIS discount rate.

        Returns
        -------
        payoffs : np.ndarray, shape (n_paths,)
            Discounted payoff for each path.
        """
        n_paths, n_obs, _ = paths.shape
        notional = self.notional

        # Performance = Sₜ / K  (relative to inception spot)
        # shape: (n_paths, n_obs, n_assets)
        perf = paths / K[np.newaxis, np.newaxis, :]
        worst_of = perf.min(axis=2)  # (n_paths, n_obs)

        payoffs = np.zeros(n_paths, dtype=np.float64)
        alive = np.ones(n_paths, dtype=bool)

        for k in range(n_obs):
            q = k + 1                                   # 1-indexed quarter
            t_k = q * self.coupon_freq
            # Memory coupon: pay ALL q quarters of coupon if note autocalls here
            memory_coupon = q * self.coupon_rate * self.coupon_freq * notional
            discount = np.exp(-rate * t_k)
            is_last = k == n_obs - 1

            triggered = alive & (worst_of[:, k] >= self.autocall_level)

            if not is_last:
                # Early autocall: return principal + accumulated coupons
                payoffs[triggered] = (notional + memory_coupon) * discount
                alive[triggered] = False
            else:
                # ── Maturity ──────────────────────────────────────────
                # (1) Autocall at maturity
                payoffs[triggered] = (notional + memory_coupon) * discount
                alive[triggered] = False

                # (2) Above barrier, no autocall — principal returned
                above_barrier = alive & (worst_of[:, k] >= self.barrier)
                payoffs[above_barrier] = notional * discount
                alive[above_barrier] = False

                # (3) Below barrier — proportional loss
                # payoff = worst-of performance × notional, discounted
                below_barrier = alive   # all remaining paths
                payoffs[below_barrier] = (
                    worst_of[below_barrier, k] * notional * discount
                )
                alive[below_barrier] = False

        return payoffs
