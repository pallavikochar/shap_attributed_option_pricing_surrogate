"""
Structured product pricer via static replication — FIN513 Project 1.

Supports Dual Directional Buffered Participation Securities (EDGAR Choice #1-4).

Payoff (x = S_T/S₀, B = 1-buffer, C = cap, M = min_payment, part = participation):

  f(x) = M + x                                    x < B     (below buffer)
         2 - x                                    B ≤ x ≤ 1  (absolute-return buffer zone)
         1 + (x-1)·part                           1 < x ≤ C  (upside participation)
         1 + (C-1)·part                           x > C      (capped)

Static replication portfolio (all options European, normalized to S₀=1):

  f(x) = M · e^{-rT}              ZCB (floor)
       + e^{-qT}                  Long Forward (1 unit of x)
       + D · DigitalCall(K=B)     Jump at buffer: D = 2-2B-M
       - 2 · Call(K=B)            Slope change -2 at B
       + 2 · Call(K=1)            Slope change +2 at ATM
       - part · Call(K=C)         Cap

Verification: f(B) = 2-B (absolute return); f(1) = 1 (ATM continuity); in-out parity holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .analytics import bsm, digital as _digital


@dataclass
class Component:
    label:         str
    position:      str    # 'long' | 'short'
    quantity:      float  # number of contracts (signed)
    kind:          str    # 'zcb' | 'forward' | 'digital_call' | 'call' | 'put'
    strike:        float  # relative to S₀ (0.0 for zcb / forward)
    vol:           float
    unit_price:    float  # BSM price of 1 unit (normalised)
    value:         float  # net $ value = signed_qty × unit_price × notional


@dataclass
class StructuredResult:
    fair_value:      float
    components:      list[Component]
    issue_price:     float
    issuer_estimate: float
    premium:         float           # issue_price - fair_value (embedded fees)
    payoff_xs:       list[float]     # x-values for payoff diagram
    payoff_note:     list[float]     # note payoff in $ at each x
    payoff_index:    list[float]     # index payoff in $ at each x
    sensitivity:     dict            # vol / rate / div bump results
    params:          dict


def price_dual_directional_buffered(
    r: float,
    q: float,
    vol: float,
    T: float,
    buffer:          float          = 0.10,
    cap:             float          = 1.1225,
    min_payment:     float          = 0.10,
    participation:   float          = 1.00,
    notional:        float          = 1000.0,
    issue_price:     float          = 1000.0,
    issuer_estimate: float          = 970.0,
    vol_at_buffer:   Optional[float] = None,
    vol_at_atm:      Optional[float] = None,
    vol_at_cap:      Optional[float] = None,
) -> StructuredResult:
    """
    Value a dual-directional buffered participation note via static replication.

    Parameters
    ----------
    r, q, vol, T   : risk-free rate, dividend yield, flat IV, TTM (years)
    buffer         : buffer amount (0.10 = 10%, so B = 0.90)
    cap            : cap level as fraction of S₀ (e.g. 1.1225)
    min_payment    : minimum payout as fraction of notional (e.g. 0.10)
    participation  : upside participation (1.0 = 100%)
    notional       : face value per security (default $1,000)
    issue_price    : offering price per security
    issuer_estimate: issuer's own fair value (from term sheet)
    vol_at_buffer, vol_at_atm, vol_at_cap : optional per-strike vol overrides
    """
    B    = 1.0 - buffer
    C    = cap
    M    = min_payment
    part = participation

    # Per-strike vols (fall back to flat vol)
    σ_B = vol_at_buffer if vol_at_buffer is not None else vol
    σ_1 = vol_at_atm    if vol_at_atm    is not None else vol
    σ_C = vol_at_cap    if vol_at_cap    is not None else vol

    # Digital jump: payoff at B⁻ = M + B, payoff at B⁺ = 2 - B → jump = 2 - 2B - M
    D = 2.0 - 2.0 * B - M

    def _price_portfolio(vb, v1, vc):
        zcb  = M * np.exp(-r * T)
        fwd  = np.exp(-q * T)
        dig  = _digital(1.0, B, r, q, vb, T, 'call', A=1.0).price
        c_B  = bsm(1.0, B,   r, q, vb, T, 'call').price
        c_1  = bsm(1.0, 1.0, r, q, v1, T, 'call').price
        c_C  = bsm(1.0, C,   r, q, vc, T, 'call').price
        total = zcb + fwd + D * dig - 2.0 * c_B + 2.0 * c_1 - part * c_C
        return total * notional, zcb, fwd, dig, c_B, c_1, c_C

    fair, zcb_pv, fwd_pv, dig_pv, c_B_pv, c_1_pv, c_C_pv = _price_portfolio(σ_B, σ_1, σ_C)

    components = [
        Component("ZCB — floor payment",                   "long",  M,    "zcb",          0.0, 0.0, float(np.exp(-r*T)),    zcb_pv * notional),
        Component("Long Forward — index exposure",          "long",  1.0,  "forward",      1.0, 0.0, fwd_pv,                 fwd_pv * notional),
        Component(f"Long Digital Call  K={B:.2f}  A={D:.3f}", "long",  D,    "digital_call", B,   σ_B, dig_pv,            D * dig_pv  * notional),
        Component(f"Short 2× Call  K={B:.2f}",             "short", 2.0,  "call",         B,   σ_B, c_B_pv,           -2.0 * c_B_pv * notional),
        Component("Long 2× Call  K=1.00 (ATM)",            "long",  2.0,  "call",         1.0, σ_1, c_1_pv,            2.0 * c_1_pv * notional),
        Component(f"Short {part:.0%} Call  K={C:.4f} (cap)", "short", part, "call",        C,   σ_C, c_C_pv,         -part * c_C_pv * notional),
    ]

    # ── Payoff diagram ───────────────────────────────────────────────────────
    xs = np.linspace(0.0, 1.70, 341)
    note_payoff, index_payoff = [], []
    for x in xs:
        if x < B:
            v = M + x
        elif x <= 1.0:
            v = 2.0 - x
        else:
            v = min(1.0 + (x - 1.0) * part, 1.0 + (C - 1.0) * part)
        note_payoff.append(round(v * notional, 2))
        index_payoff.append(round(x * notional, 2))

    # ── Sensitivity analysis ─────────────────────────────────────────────────
    def bump(dvol_b=0, dvol_1=0, dvol_c=0, dr=0, dq=0):
        v, *_ = _price_portfolio(σ_B + dvol_b, σ_1 + dvol_1, σ_C + dvol_c)
        # Need separate helper that uses bumped r, q
        zcb_   = M * np.exp(-(r+dr) * T)
        fwd_   = np.exp(-(q+dq) * T)
        dig_   = _digital(1.0, B, r+dr, q+dq, σ_B+dvol_b, T, 'call', A=1.0).price
        cB_    = bsm(1.0, B,   r+dr, q+dq, σ_B+dvol_b, T, 'call').price
        c1_    = bsm(1.0, 1.0, r+dr, q+dq, σ_1+dvol_1, T, 'call').price
        cC_    = bsm(1.0, C,   r+dr, q+dq, σ_C+dvol_c, T, 'call').price
        return (zcb_ + fwd_ + D*dig_ - 2*cB_ + 2*c1_ - part*cC_) * notional

    base = fair
    sensitivity = {
        "vega_flat_+1pp":    round(bump(dvol_b=0.01, dvol_1=0.01, dvol_c=0.01) - base, 4),
        "vega_flat_-1pp":    round(bump(dvol_b=-0.01,dvol_1=-0.01,dvol_c=-0.01)- base, 4),
        "rho_+50bps":        round(bump(dr=0.005)  - base, 4),
        "rho_-50bps":        round(bump(dr=-0.005) - base, 4),
        "div_+25bps":        round(bump(dq=0.0025) - base, 4),
        "div_-25bps":        round(bump(dq=-0.0025)- base, 4),
        "vega_buffer_+1pp":  round(bump(dvol_b=0.01)  - base, 4),
        "vega_atm_+1pp":     round(bump(dvol_1=0.01)  - base, 4),
        "vega_cap_+1pp":     round(bump(dvol_c=0.01)  - base, 4),
    }

    return StructuredResult(
        fair_value      = round(fair, 4),
        components      = components,
        issue_price     = issue_price,
        issuer_estimate = issuer_estimate,
        premium         = round(issue_price - fair, 4),
        payoff_xs       = [round(float(x), 4) for x in xs],
        payoff_note     = note_payoff,
        payoff_index    = index_payoff,
        sensitivity     = sensitivity,
        params          = {
            "B": B, "C": C, "M": M, "D": D, "part": part,
            "vol_flat": vol, "vol_B": σ_B, "vol_1": σ_1, "vol_C": σ_C,
            "r": r, "q": q, "T": T,
        }
    )
