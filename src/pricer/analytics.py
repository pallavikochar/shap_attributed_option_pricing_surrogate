"""
Closed-form option pricing formulas — FIN513 §2–§8 reference.

Products implemented:
  BSM           European call/put + full Greeks (§2, §9)
  Digital       Cash-or-nothing call/put (§4)
  Margrabe      Exchange option max(S2-S1, 0) (§5)
  Garman-Kohlhagen  FX call/put (§7)
  GeometricAvgCall  2-asset geometric average call (§6)

All formulas use:
  d1 = [ln(S/K) + (b + σ²/2)T] / (σ√T)
  d2 = d1 - σ√T
where b = cost-of-carry = r - q for equity, r_dom - r_for for FX.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.stats import norm


@dataclass
class AnalyticsResult:
    price: float
    method: str
    greeks: dict = field(default_factory=dict)
    formula_note: str = ""


def fwd_rate(r_t1: float, t1: float, r_t3: float, t3: float) -> float:
    """
    Forward OIS rate F0(T1, T3) from two spot rates.
    FIN513 §3: F0(T1,T3) = [r(0,T3)·T3 − r(0,T1)·T1] / (T3 − T1)
    """
    return (r_t3 * t3 - r_t1 * t1) / (t3 - t1)


def ois_rate_from_df(df: float, T: float) -> float:
    """Spot OIS rate from discount factor P(0,T). r = −ln(P)/T."""
    return -np.log(df) / T


def _d1d2(S: float, K: float, b: float, sigma: float, T: float) -> tuple[float, float]:
    """Generalised Black d1, d2 (cost-of-carry b)."""
    d1 = (np.log(S / K) + (b + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(d1), float(d2)


# ── BSM ──────────────────────────────────────────────────────────────────────

def bsm(S: float, K: float, r: float, d: float, sigma: float, T: float,
        option_type: str = "call") -> AnalyticsResult:
    """
    Black-Scholes-Merton European call/put.
    FIN513 §2, §9:
        C = S·e^{-dT}·N(d1) − K·e^{-rT}·N(d2)
        P = K·e^{-rT}·N(-d2) − S·e^{-dT}·N(-d1)
    Greeks: Δ, Γ, ν (vega), Θ, ρ.
    """
    b = r - d
    d1, d2 = _d1d2(S, K, b, sigma, T)
    ed = np.exp(-d * T)
    er = np.exp(-r * T)
    phi1 = norm.pdf(d1)

    if option_type == "call":
        price = S * ed * norm.cdf(d1) - K * er * norm.cdf(d2)
        delta = ed * norm.cdf(d1)
        theta = (
            -S * ed * phi1 * sigma / (2 * np.sqrt(T))
            - r * K * er * norm.cdf(d2)
            + d * S * ed * norm.cdf(d1)
        )
        rho_v = K * T * er * norm.cdf(d2)
    else:
        price = K * er * norm.cdf(-d2) - S * ed * norm.cdf(-d1)
        delta = ed * (norm.cdf(d1) - 1)
        theta = (
            -S * ed * phi1 * sigma / (2 * np.sqrt(T))
            + r * K * er * norm.cdf(-d2)
            - d * S * ed * norm.cdf(-d1)
        )
        rho_v = -K * T * er * norm.cdf(-d2)

    gamma = ed * phi1 / (S * sigma * np.sqrt(T))
    vega  = S * ed * phi1 * np.sqrt(T)

    return AnalyticsResult(
        price=float(price),
        method="Black-Scholes-Merton",
        formula_note="d1=[ln(S/K)+(r−d+σ²/2)T]/(σ√T), d2=d1−σ√T",
        greeks={
            "Δ (delta)":  round(float(delta), 6),
            "Γ (gamma)":  round(float(gamma), 6),
            "ν (vega)":   round(float(vega / 100), 6),    # per 1 pp vol
            "Θ (theta)":  round(float(theta / 365), 6),   # per calendar day
            "ρ (rho)":    round(float(rho_v / 100), 6),   # per 1 pp rate
        },
    )


def bsm_4date(S: float, K: float,
              r_t2: float, r_t1: float, r_t3: float,
              d: float, sigma: float,
              T2: float, T1: float, T3: float,
              option_type: str = "call") -> AnalyticsResult:
    """
    BSM with correct 4-date OIS convention (FIN513 §3).

    T0 = 0  (pricing)
    T1      settlement  — cash paid in
    T2      valuation   — payoff determined (σ measured to here)
    T3      maturity    — payoff paid out

    Two rates (§3):
        r1 = r(0, T2)  [spot, used in drift / forward growth]
        r2 = F0(T1,T3) [fwd,  used in discounting T1→T3]

    Correct formula:
        C = e^{-r2(T3-T1)} [S0·e^{(r1-d)T2}·N(d1) − K·N(d2)]
        P = e^{-r2(T3-T1)} [K·N(-d2) − S0·e^{(r1-d)T2}·N(-d1)]
    d1 = [ln(S/K) + (r1-d+σ²/2)T2] / (σ√T2)
    """
    r2 = fwd_rate(r_t1, T1, r_t3, T3)
    fwd_growth = S * np.exp((r_t2 - d) * T2)   # forward price to T2
    disc = np.exp(-r2 * (T3 - T1))

    d1 = (np.log(S / K) + (r_t2 - d + 0.5 * sigma**2) * T2) / (sigma * np.sqrt(T2))
    d2 = d1 - sigma * np.sqrt(T2)

    if option_type == "call":
        price = disc * (fwd_growth * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        price = disc * (K * norm.cdf(-d2) - fwd_growth * norm.cdf(-d1))

    return AnalyticsResult(
        price=float(price),
        method="BSM 4-Date OIS",
        formula_note=(
            f"r1=r(0,T2)={r_t2:.4f}, r2=F0(T1,T3)={r2:.4f}; "
            "growth uses r1, discount uses r2"
        ),
        greeks={
            "r1 (growth)":     round(r_t2, 6),
            "r2 (fwd disc.)":  round(r2,   6),
            "F(0,T1,T3)":      round(r2,   6),
        },
    )


# ── Digital ──────────────────────────────────────────────────────────────────

def digital(S: float, K: float, r: float, d: float, sigma: float, T: float,
            option_type: str = "call", A: float = 1.0) -> AnalyticsResult:
    """
    Cash-or-nothing digital call/put.
    FIN513 §4:
        DC = A·e^{-rT}·N(d2)
        DP = A·e^{-rT}·N(−d2)
    Smile adjustment (not implemented here):
        DCadj = A[e^{-rT}N(d2) − Vega·∂σ/∂K]
    """
    _, d2 = _d1d2(S, K, r - d, sigma, T)
    er = np.exp(-r * T)
    if option_type == "call":
        price = A * er * norm.cdf(d2)
    else:
        price = A * er * norm.cdf(-d2)
    return AnalyticsResult(
        price=float(price),
        method="Digital (Cash-or-Nothing) BSM",
        formula_note="DC = A·e^{-rT}·N(d2) ; DP = A·e^{-rT}·N(−d2)",
        greeks={},
    )


# ── Margrabe (Exchange Option) ────────────────────────────────────────────────

def margrabe(S1: float, S2: float,
             sigma1: float, sigma2: float, rho: float, T: float,
             div1: float = 0.0, div2: float = 0.0) -> AnalyticsResult:
    """
    Exchange option max(S2 − S1, 0) — Margrabe (1978).
    FIN513 §5:
        σ3 = √(σ1² + σ2² − 2ρσ1σ2)
        V  = S2·e^{-d2·T}·N(d1) − S1·e^{-d1·T}·N(d2)
        d1 = [ln(S2/S1) + (d1−d2 + σ3²/2)T] / (σ3√T)
    Uses S1 as numeraire (Girsanov).
    """
    sigma3 = float(np.sqrt(sigma1 ** 2 + sigma2 ** 2 - 2 * rho * sigma1 * sigma2))
    if sigma3 < 1e-10:
        price = max(S2 * np.exp(-div2 * T) - S1 * np.exp(-div1 * T), 0.0)
        return AnalyticsResult(price=float(price), method="Margrabe (1978)", greeks={"σ₃": 0.0})

    d1 = (np.log(S2 / S1) + (div1 - div2 + 0.5 * sigma3 ** 2) * T) / (sigma3 * np.sqrt(T))
    d2 = d1 - sigma3 * np.sqrt(T)
    price = (S2 * np.exp(-div2 * T) * norm.cdf(d1)
             - S1 * np.exp(-div1 * T) * norm.cdf(d2))
    return AnalyticsResult(
        price=float(max(price, 0.0)),
        method="Margrabe (1978)",
        formula_note="σ₃=√(σ₁²+σ₂²−2ρσ₁σ₂), d1=[ln(S2/S1)+σ₃²/2·T]/(σ₃√T)",
        greeks={
            "Δ₁ (−N(d2))":    round(float(-np.exp(-div1 * T) * norm.cdf(d2)),  6),
            "Δ₂ (+N(d1))":    round(float( np.exp(-div2 * T) * norm.cdf(d1)),  6),
            "σ₃ (spread vol)": round(sigma3, 6),
        },
    )


# ── Garman-Kohlhagen (FX) ────────────────────────────────────────────────────

def garman_kohlhagen(e0: float, K: float, r_dom: float, r_for: float,
                     sigma: float, T: float,
                     option_type: str = "call") -> AnalyticsResult:
    """
    FX European call/put — Garman-Kohlhagen (1983).
    FIN513 §7:
        de/e = (r − rP)dt + σdW^R   [r_for acts as dividend yield]
        C = e^{-rP·T}·e0·N(d1) − K·e^{-r·T}·N(d2)
    """
    b = r_dom - r_for
    d1, d2 = _d1d2(e0, K, b, sigma, T)
    ed = np.exp(-r_for * T)
    er = np.exp(-r_dom * T)
    phi1 = norm.pdf(d1)
    if option_type == "call":
        price = ed * e0 * norm.cdf(d1) - K * er * norm.cdf(d2)
        delta = ed * norm.cdf(d1)
    else:
        price = K * er * norm.cdf(-d2) - ed * e0 * norm.cdf(-d1)
        delta = ed * (norm.cdf(d1) - 1)
    vega = e0 * ed * phi1 * np.sqrt(T)
    return AnalyticsResult(
        price=float(price),
        method="Garman-Kohlhagen (1983)",
        formula_note="r_for acts as div yield; d1=[ln(e0/K)+(r−rP+σ²/2)T]/(σ√T)",
        greeks={
            "Δ (delta)": round(float(delta), 6),
            "ν (vega)":  round(float(vega / 100), 6),
        },
    )


# ── Geometric Average Call (2-asset) ─────────────────────────────────────────

def geometric_average_call(S1: float, S2: float, K: float,
                            sigma1: float, sigma2: float, rho: float,
                            r: float, T: float,
                            div1: float = 0.0, div2: float = 0.0) -> AnalyticsResult:
    """
    2-asset geometric average call: max(√(S1T·S2T) − K, 0).
    FIN513 §6:
        Z0 = √(S1·S2),  σY = √(σ1²+σ2²+2ρσ1σ2)
        Under Q: dZ/Z = r·dt + (σY/2)·dW^R
        d1 = [ln(Z0/K) + (r + σY²/8)T] / ((σY/2)·√T)
    (Exact closed-form because geometric average of log-normals is log-normal.)
    """
    Z0 = float(np.sqrt(S1 * S2))
    sigmaY = float(np.sqrt(sigma1 ** 2 + sigma2 ** 2 + 2 * rho * sigma1 * sigma2))
    a = sigmaY / 2                        # effective vol of geometric average
    b = r - (div1 + div2) / 2            # cost-of-carry for Z
    if a < 1e-10 or Z0 <= 0 or T <= 0:
        return AnalyticsResult(price=float(max(Z0 - K, 0.0)),
                               method="Geometric Average (Closed-Form)", greeks={})
    d1 = (np.log(Z0 / K) + (b + 0.5 * a ** 2) * T) / (a * np.sqrt(T))
    d2 = d1 - a * np.sqrt(T)
    price = np.exp(-r * T) * (Z0 * np.exp(b * T) * norm.cdf(d1) - K * norm.cdf(d2))
    return AnalyticsResult(
        price=float(max(price, 0.0)),
        method="Geometric Average (Closed-Form)",
        formula_note="Z0=√(S1·S2), a=σY/2, d1=[ln(Z0/K)+(b+a²/2)T]/(a√T)",
        greeks={
            "σ_eff (= σY/2)": round(a, 6),
            "σY":             round(sigmaY, 6),
        },
    )
