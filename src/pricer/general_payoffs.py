"""
MC payoff functions for all supported product types.

Each function:
  - takes paths (n_paths, n_obs, n_assets) of absolute prices
  - returns undiscounted per-path payoffs as np.ndarray (n_paths,)
  - caller discounts externally (MCEngine handles this)

Observation convention: discrete — payoff conditions checked only at obs_times.
"""

from __future__ import annotations

import numpy as np


# ── Single-asset vanilla ───────────────────────────────────────────────────

def vanilla_call(paths: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(paths[:, -1, 0] - K, 0.0)


def vanilla_put(paths: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(K - paths[:, -1, 0], 0.0)


# ── Digital (cash-or-nothing) ─────────────────────────────────────────────

def digital_call(paths: np.ndarray, K: float, A: float = 1.0) -> np.ndarray:
    return A * (paths[:, -1, 0] >= K).astype(float)


def digital_put(paths: np.ndarray, K: float, A: float = 1.0) -> np.ndarray:
    return A * (paths[:, -1, 0] <= K).astype(float)


# ── Barrier options (discrete obs) ───────────────────────────────────────

def barrier_down_in_call(paths: np.ndarray, K: float, B: float) -> np.ndarray:
    """Activates only if any obs price ≤ B. Pays max(ST-K, 0) at maturity."""
    touched = (paths[:, :, 0] <= B).any(axis=1)
    return np.maximum(paths[:, -1, 0] - K, 0.0) * touched


def barrier_down_out_call(paths: np.ndarray, K: float, B: float) -> np.ndarray:
    """Dies if any obs price ≤ B. In-out parity: DO = Vanilla - DI."""
    alive = ~(paths[:, :, 0] <= B).any(axis=1)
    return np.maximum(paths[:, -1, 0] - K, 0.0) * alive


def barrier_up_in_call(paths: np.ndarray, K: float, B: float) -> np.ndarray:
    """Activates if any obs price ≥ B."""
    touched = (paths[:, :, 0] >= B).any(axis=1)
    return np.maximum(paths[:, -1, 0] - K, 0.0) * touched


def barrier_up_out_call(paths: np.ndarray, K: float, B: float) -> np.ndarray:
    """Dies if any obs price ≥ B."""
    alive = ~(paths[:, :, 0] >= B).any(axis=1)
    return np.maximum(paths[:, -1, 0] - K, 0.0) * alive


def barrier_down_in_put(paths: np.ndarray, K: float, B: float) -> np.ndarray:
    touched = (paths[:, :, 0] <= B).any(axis=1)
    return np.maximum(K - paths[:, -1, 0], 0.0) * touched


def barrier_down_out_put(paths: np.ndarray, K: float, B: float) -> np.ndarray:
    alive = ~(paths[:, :, 0] <= B).any(axis=1)
    return np.maximum(K - paths[:, -1, 0], 0.0) * alive


# ── 2-asset: exchange option (Margrabe) ───────────────────────────────────

def exchange_option(paths: np.ndarray) -> np.ndarray:
    """max(S2T - S1T, 0). Requires n_assets ≥ 2."""
    return np.maximum(paths[:, -1, 1] - paths[:, -1, 0], 0.0)


# ── 2-asset: geometric average call ──────────────────────────────────────

def geometric_avg_call(paths: np.ndarray, K: float) -> np.ndarray:
    """max(√(S1T·S2T) - K, 0). Requires n_assets ≥ 2."""
    geo = np.sqrt(paths[:, -1, 0] * paths[:, -1, 1])
    return np.maximum(geo - K, 0.0)


def geometric_avg_put(paths: np.ndarray, K: float) -> np.ndarray:
    geo = np.sqrt(paths[:, -1, 0] * paths[:, -1, 1])
    return np.maximum(K - geo, 0.0)


# ── FX option (GK) ────────────────────────────────────────────────────────

def fx_call(paths: np.ndarray, K: float) -> np.ndarray:
    """max(eT - K, 0). Paths should use FX spot as asset 0."""
    return np.maximum(paths[:, -1, 0] - K, 0.0)


def fx_put(paths: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(K - paths[:, -1, 0], 0.0)


# ── Quanto option ─────────────────────────────────────────────────────────

def quanto_call(paths: np.ndarray, K: float) -> np.ndarray:
    """
    Quanto call: max(ST - K, 0) in domestic currency.
    Paths must be simulated with quanto-adjusted drift
        μ_Q = rY - d - ρ·σ·σe
    so the payoff function itself is just a vanilla call.
    """
    return np.maximum(paths[:, -1, 0] - K, 0.0)


def quanto_put(paths: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(K - paths[:, -1, 0], 0.0)


# ── Asian (arithmetic average) ────────────────────────────────────────────

def asian_avg_call(paths: np.ndarray, K: float) -> np.ndarray:
    """max(avg(S_t1..STn) - K, 0). Average over all observation dates."""
    avg = paths[:, :, 0].mean(axis=1)
    return np.maximum(avg - K, 0.0)


def asian_avg_put(paths: np.ndarray, K: float) -> np.ndarray:
    avg = paths[:, :, 0].mean(axis=1)
    return np.maximum(K - avg, 0.0)


# ── Callable yield note (FIN513 §18 style) ──────────────────────────────

def callable_yield_note(
    paths: np.ndarray,
    K: float,           # coupon barrier (fraction of S0, e.g. 0.70)
    coupon: float,      # coupon per observation (e.g. 0.035 = 3.5%)
    rate: float,
    obs_times: np.ndarray,
    notional: float = 1.0,
    callable_by_issuer: bool = True,
) -> np.ndarray:
    """
    Callable yield note from FIN513 §18:
      - At each obs: pay coupon if S ≥ K·S0; issuer may call at notional+coupon.
      - At maturity: pay notional if S ≥ K·S0, else notional·(ST / (K·S0)).

    paths: absolute prices (S0 = 1.0 in normalised world, K is fraction of S0).
    """
    n_paths, n_obs, _ = paths.shape
    payoffs = np.zeros(n_paths)
    alive   = np.ones(n_paths, dtype=bool)
    # S0 = 1.0 in normalised world; coupon barrier = K (fraction)
    coupon_barrier = K

    for k in range(n_obs):
        t_k = obs_times[k]
        disc = np.exp(-rate * t_k)
        S_k  = paths[:, k, 0]
        above_cb = alive & (S_k >= coupon_barrier)
        is_last  = (k == n_obs - 1)

        if is_last:
            # maturity: principal + coupon if above barrier, else proportional loss
            payoffs[above_cb]  += disc * (notional + coupon) * above_cb[above_cb].astype(float)
            below_cb = alive & ~above_cb
            payoffs[below_cb]  += disc * notional * (S_k[below_cb] / coupon_barrier)
            alive[alive] = False
        else:
            # coupon payment
            payoffs[above_cb] += disc * coupon
            if callable_by_issuer:
                # Issuer calls at notional + coupon if above par (S ≥ S0 = 1.0)
                called = alive & (S_k >= 1.0)
                payoffs[called] += disc * notional
                alive[called] = False

    return payoffs


# ── Enhanced Trigger Jump (worst-of, Asian averaging, digital trigger) ──────

def trigger_jump_worst_of(
    paths: np.ndarray,
    threshold: float = 0.75,
    upside: float = 0.1145,
    n_avg_dates: int = 5,
) -> np.ndarray:
    """
    Morgan Stanley-style Enhanced Trigger Jump Security.

    Final level = arithmetic avg of last n_avg_dates observations per asset.
    Worst return = min across assets of (final_avg / S0); S0=1 in normalised paths.

    Payoff:
        1 + upside    if worst_return >= threshold   (digital jump: principal + fixed gain)
        worst_return  if worst_return <  threshold   (1:1 downside, can go to 0)

    paths : (n_paths, n_obs, n_assets) normalised so S₀ = 1 for each asset.
    """
    n_avg = min(n_avg_dates, paths.shape[1])
    final_avg    = paths[:, -n_avg:, :].mean(axis=1)   # (n_paths, n_assets)
    worst_return = final_avg.min(axis=1)                # (n_paths,)
    return np.where(worst_return >= threshold, 1.0 + upside, worst_return)
