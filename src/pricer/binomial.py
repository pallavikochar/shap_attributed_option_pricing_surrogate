"""
Binomial tree option pricers — FIN513 §10, §14.

Supported tree methods:
  CRR   Cox-Ross-Rubinstein (1979): u=e^{σ√Δt}, d=1/u, O(1/N) convergence.
  LR    Leisen-Reimer (1995): Peizer-Pratt inversion of N(d₁), N(d₂);
          O(1/N²) convergence for European options; N should be odd.
  JR    Jarrow-Rudd (1983): equal-probability tree (q=½), drift in u/d.
  Tian  Tian (1993): third-moment matching; better for barrier-adjacent nodes.

All methods share the same backward induction kernel.
BD (Broadie-Detemple) correction applied at i=N-1 for digital payoffs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class BinomialResult:
    price:        float
    method:       str
    n_steps:      int
    formula_note: str = ""


# ── BSM helpers for BD digital correction ────────────────────────────────────

def _d1d2_safe(S, K, b, sigma, T):
    d1 = (np.log(S / K) + (b + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T) + 1e-15)
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


# ── Tree parameter constructors ───────────────────────────────────────────────

def _crr_params(b: float, sigma: float, dt: float, **_):
    """Cox-Ross-Rubinstein (1979) — symmetric log-space tree."""
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    q = (np.exp(b * dt) - d) / (u - d)
    return u, d, q


def _jr_params(b: float, sigma: float, dt: float, **_):
    """Jarrow-Rudd (1983) — equal-probability tree, q = 1/2."""
    drift = (b - 0.5 * sigma**2) * dt
    u = np.exp(drift + sigma * np.sqrt(dt))
    d = np.exp(drift - sigma * np.sqrt(dt))
    q = 0.5
    return u, d, q


def _tian_params(b: float, sigma: float, dt: float, **_):
    """Tian (1993) — third-moment matched tree."""
    V = np.exp(sigma**2 * dt)
    M = np.exp(b * dt)
    disc = np.sqrt(V**2 + 2 * V - 3)
    u = 0.5 * M * V * (V + 1 + disc)
    d = 0.5 * M * V * (V + 1 - disc)
    q = (M - d) / (u - d)
    return u, d, q


def _peizer_pratt_h(z: float, n: int) -> float:
    """Peizer-Pratt (1979) normal CDF inversion used by Leisen-Reimer."""
    denom = n + 1/3 + 0.1 / (n + 1)
    inside = max(0.0, 0.25 - 0.25 * np.exp(-(z / denom)**2 * (n + 1/6)))
    return 0.5 + np.sign(z) * np.sqrt(inside)


def _lr_params(b: float, sigma: float, dt: float,
               S: float = 1.0, K: float = 1.0, T: float = 1.0, N: int = 201, **_):
    """Leisen-Reimer (1995) — Peizer-Pratt inversion; O(1/N²) for Europeans."""
    if N % 2 == 0:
        N += 1   # LR accuracy is best for odd N
    d1 = (np.log(S / K) + (b + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T) + 1e-15)
    d2 = d1 - sigma * np.sqrt(T)
    p1 = _peizer_pratt_h(d1, N)   # stock-measure up-probability
    p2 = _peizer_pratt_h(d2, N)   # risk-neutral up-probability
    u = np.exp(b * dt) * p1 / (p2 + 1e-15)
    d = (np.exp(b * dt) - p2 * u) / (1.0 - p2 + 1e-15)
    return u, d, p2


_PARAM_FN = {
    "CRR":  _crr_params,
    "JR":   _jr_params,
    "Tian": _tian_params,
    "LR":   _lr_params,
}

_FORMULA = {
    "CRR":  "u=e^{σ√Δt}, d=1/u, q=(e^{bΔt}−d)/(u−d)",
    "JR":   "u=e^{(b−σ²/2)Δt+σ√Δt}, d=e^{(b−σ²/2)Δt−σ√Δt}, q=½",
    "Tian": "V=e^{σ²Δt}, u=M·V/2·(V+1+√(V²+2V−3)), 3rd-moment matched",
    "LR":   "p₁=PP_h(d₁,N), p₂=PP_h(d₂,N); u=e^{bΔt}·p₁/p₂, O(1/N²) convergence",
}


# ── Main pricer ───────────────────────────────────────────────────────────────

def binomial_tree(
    S: float,
    K: float,
    r: float,
    d: float,
    sigma: float,
    T: float,
    option_type:   str = "call",
    exercise:      str = "european",
    N:             int = 200,
    payoff_type:   str = "vanilla",
    A:             float = 1.0,
    tree_method:   str = "CRR",
) -> BinomialResult:
    """
    Binomial tree pricer supporting CRR, LR, JR, and Tian methods.

    Parameters
    ----------
    S, K        : spot, strike
    r, d        : risk-free rate, continuous dividend yield
    sigma       : volatility
    T           : time to maturity (years)
    option_type : 'call' or 'put'
    exercise    : 'european' or 'american'
    N           : number of time steps
    payoff_type : 'vanilla' or 'digital'
    A           : digital payout amount (default 1.0)
    tree_method : 'CRR' | 'LR' | 'JR' | 'Tian'
    """
    tree_method = tree_method.upper() if tree_method.upper() != "TIAN" else "Tian"
    tree_method = tree_method if tree_method in _PARAM_FN else "CRR"

    b    = r - d
    dt   = T / N
    disc = np.exp(-r * dt)

    # Force odd N for LR (improves centering)
    if tree_method == "LR" and N % 2 == 0:
        N += 1

    u, dv, q = _PARAM_FN[tree_method](
        b=b, sigma=sigma, dt=dt, S=S, K=K, T=T, N=N
    )

    if not (0.0 < q < 1.0):
        # Degenerate parameters — fall back to CRR
        u, dv, q = _crr_params(b, sigma, dt)
        tree_method = "CRR (fallback)"

    # ── Terminal stock prices ────────────────────────────────────────────────
    j  = np.arange(N + 1)
    ST = S * (u ** j) * (dv ** (N - j))

    # ── Terminal payoffs ─────────────────────────────────────────────────────
    if payoff_type == "vanilla":
        V = np.maximum(ST - K, 0.0) if option_type == "call" else np.maximum(K - ST, 0.0)
    else:  # digital
        V = A * (ST >= K).astype(float) if option_type == "call" else A * (ST <= K).astype(float)

    # ── BD correction for digital (FIN513 §14) ───────────────────────────────
    if payoff_type == "digital":
        S_prev = S * (u ** np.arange(N)) * (dv ** (N - 1 - np.arange(N)))
        if option_type == "call":
            _, d2 = _d1d2_safe(S_prev, K, b, sigma, dt)
            V_bd = A * np.exp(-r * dt) * norm.cdf(d2)
        else:
            _, d2 = _d1d2_safe(S_prev, K, b, sigma, dt)
            V_bd = A * np.exp(-r * dt) * norm.cdf(-d2)
        V = disc * (q * V_bd[1:] + (1 - q) * V_bd[:-1])
        for i in range(N - 2, 0, -1):
            Si = S * (u ** np.arange(i + 1)) * (dv ** (i - np.arange(i + 1)))
            V  = disc * (q * V[1:] + (1 - q) * V[:-1])
            if exercise == "american":
                exer_val = np.maximum(Si - K, 0.0) if option_type == "call" else np.maximum(K - Si, 0.0)
                V = np.maximum(V, exer_val)
        return BinomialResult(
            price=float(disc * (q * V[1] + (1 - q) * V[0])),
            method=f"{tree_method} Binomial (N={N}, BD digital fix)",
            n_steps=N,
            formula_note=_FORMULA.get(tree_method, "") + " | BD fix at i=N−1",
        )

    # ── Vanilla: standard backward induction ─────────────────────────────────
    for i in range(N - 1, -1, -1):
        V = disc * (q * V[1:] + (1 - q) * V[:-1])
        if exercise == "american":
            Si = S * (u ** np.arange(i + 1)) * (dv ** (i - np.arange(i + 1)))
            exer_val = np.maximum(Si - K, 0.0) if option_type == "call" else np.maximum(K - Si, 0.0)
            V = np.maximum(V, exer_val)

    return BinomialResult(
        price=float(V[0]),
        method=f"{tree_method} Binomial (N={N}, {exercise} {option_type})",
        n_steps=N,
        formula_note=f"{_FORMULA.get(tree_method, '')}; Δt=T/{N}",
    )


# ── Backward-compatible alias ─────────────────────────────────────────────────

def crr(S, K, r, d, sigma, T, option_type="call", exercise="european",
        N=200, payoff_type="vanilla", A=1.0) -> BinomialResult:
    return binomial_tree(S, K, r, d, sigma, T, option_type, exercise, N, payoff_type, A, "CRR")
