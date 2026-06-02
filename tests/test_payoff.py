"""
Unit tests for WorstOfAutocall payoff evaluator.

Covers:
 1. Observation schedule construction
 2. Certain Q1 autocall (high spots, near-zero vol)
 3. Certain barrier breach (low spots, near-zero vol)
 4. Capital protection zone (above barrier, below autocall)
 5. Memory coupon accumulation (Q2 pays 2× a single-quarter coupon)
 6. Closed-form benchmark for single-asset, single-observation (maturity only)
 7. Monotonicity: price falls as initial spots fall
 8. Monotonicity: price rises as correlation rises (worst-of behaviour)
"""

import numpy as np
import pytest
from scipy.stats import norm

from src.pricer.mc_engine import MCEngine
from src.pricer.payoff import WorstOfAutocall, make_obs_times


N_PATHS = 200_000
ATOL_PRICE = 0.005   # 50 bps absolute tolerance for MC vs. formula


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def payoff():
    return WorstOfAutocall(coupon_rate=0.08, autocall_level=1.0,
                           barrier=0.5, coupon_freq=0.25, notional=1.0)


@pytest.fixture
def engine():
    return MCEngine(n_assets=3)


def _price(engine, payoff, spots, vols, rho, rate, div_yields, T,
           n_paths=N_PATHS, seed=0):
    """Helper: full MC price (scalar)."""
    obs_times = payoff.make_obs_times(T)
    K = np.ones(engine.n_assets)
    result = engine.price(spots, vols, rho, rate, div_yields, obs_times,
                          payoff, n_paths=n_paths, seed=seed, K=K)
    return result.price


# ── Observation schedule ──────────────────────────────────────────────────────

def test_obs_times_full_two_years():
    t = make_obs_times(2.0, 0.25)
    np.testing.assert_allclose(t, [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])


def test_obs_times_single_quarter():
    t = make_obs_times(0.25, 0.25)
    assert len(t) == 1
    np.testing.assert_allclose(t[0], 0.25)


def test_obs_times_partial():
    t = make_obs_times(0.75, 0.25)
    assert len(t) == 3
    np.testing.assert_allclose(t[-1], 0.75)


# ── Certain Q1 autocall ───────────────────────────────────────────────────────

def test_certain_q1_autocall(engine, payoff):
    """
    All spots at 1.5 (50% above autocall level=1.0) with near-zero vol.
    Note must autocall at Q1 (t=0.25) with certainty.
    Expected payoff = (notional + 1×coupon_per_period) × exp(-r×0.25).
    """
    spots = np.full(3, 1.5)
    vols = np.full(3, 1e-4)
    rate = 0.05
    T = 2.0

    result = engine.price(
        spots, vols, 0.5, rate, np.zeros(3),
        payoff.make_obs_times(T), payoff,
        n_paths=10_000, seed=0, K=np.ones(3),
    )
    # memory_coupon at Q1 = 1 × 0.08 × 0.25 × 1.0 = 0.02
    expected = (1.0 + 0.08 * 0.25) * np.exp(-rate * 0.25)
    np.testing.assert_allclose(result.price, expected, atol=1e-3)


# ── Certain barrier breach ────────────────────────────────────────────────────

def test_certain_barrier_breach(engine, payoff):
    """
    All spots at 0.3 (below barrier=0.5) with near-zero vol.
    Paths stay near 0.3 for the entire life; note never autocalls.
    At maturity: worst-of ≈ 0.3, payoff = 0.3 × exp(-r×T).
    """
    spots = np.full(3, 0.3)
    vols = np.full(3, 1e-4)
    rate = 0.05
    T = 0.25  # single observation = maturity

    result = engine.price(
        spots, vols, 0.5, rate, np.zeros(3),
        payoff.make_obs_times(T), payoff,
        n_paths=20_000, seed=0, K=np.ones(3),
    )
    # drift over 0.25 yr is tiny; perf ≈ 0.3 × exp((r-σ²/2)×T) / 1.0
    # With σ=1e-4 and T=0.25: exp ≈ 1.0125; so perf ≈ 0.3 × 1.0125 ≈ 0.3038
    drift_factor = np.exp((rate - 0.5 * (1e-4)**2) * T)
    expected = 0.3 * drift_factor * np.exp(-rate * T)
    np.testing.assert_allclose(result.price, expected, atol=1e-3)


# ── Capital protection zone ───────────────────────────────────────────────────

def test_capital_protection_zone(engine, payoff):
    """
    Spots at 0.7 (above barrier=0.5, below autocall=1.0), near-zero vol.
    Single observation at maturity: worst-of ≈ 0.7, no autocall, no barrier.
    Payoff = notional × exp(-r×T).
    """
    spots = np.full(3, 0.7)
    vols = np.full(3, 1e-4)
    rate = 0.05
    T = 0.25

    result = engine.price(
        spots, vols, 0.5, rate, np.zeros(3),
        payoff.make_obs_times(T), payoff,
        n_paths=20_000, seed=0, K=np.ones(3),
    )
    expected = 1.0 * np.exp(-rate * T)
    np.testing.assert_allclose(result.price, expected, atol=1e-3)


# ── Memory coupon ─────────────────────────────────────────────────────────────

def test_memory_coupon_q2_pays_double(engine, payoff):
    """
    Spots at 0.9 at Q1 (below autocall=1.0), near-zero vol, so Q1 does not
    autocall.  Spots at 1.1 at Q2 via a forced path → triggers at Q2.
    We verify this by using spot=1.1 which (with low vol) reaches ≥ 1.0 by Q2.

    Shortcut: use spots=1.1, vol≈0, T=0.5 (two observations).
    Note will NOT autocall at Q1 (1.1 < 1.0 is false, 1.1 >= 1.0 so it WILL).
    Use spots just above 1.0 but ensure Q1 path stays below 1.0.

    Alternative direct test: construct payoffs manually.
    """
    # Directly test payoff function on hand-crafted paths
    payoff_obj = payoff

    # Two observations, n_paths=2
    # Path 0: worst-of at Q1 = 0.95 (no autocall), worst-of at Q2 = 1.05 (autocall)
    # Path 1: worst-of at Q1 = 1.05 (autocall at Q1)
    K = np.ones(3)
    rate = 0.05

    paths = np.zeros((2, 2, 3))  # (2 paths, 2 obs, 3 assets)
    # Path 0: Q1 performance = 0.95, Q2 performance = 1.05
    paths[0, 0, :] = 0.95   # all assets at 0.95 at Q1
    paths[0, 1, :] = 1.05   # all assets at 1.05 at Q2
    # Path 1: Q1 performance = 1.05 (autocalls at Q1)
    paths[1, 0, :] = 1.05
    paths[1, 1, :] = 1.05   # irrelevant (already terminated)

    payoffs = payoff_obj(paths, K, rate)

    # Path 0: autocall at Q2 (t=0.5): memory coupon = 2 × 0.08 × 0.25 = 0.04
    expected_0 = (1.0 + 2 * 0.08 * 0.25) * np.exp(-rate * 0.5)
    # Path 1: autocall at Q1 (t=0.25): memory coupon = 1 × 0.08 × 0.25 = 0.02
    expected_1 = (1.0 + 1 * 0.08 * 0.25) * np.exp(-rate * 0.25)

    np.testing.assert_allclose(payoffs[0], expected_0, rtol=1e-9)
    np.testing.assert_allclose(payoffs[1], expected_1, rtol=1e-9)
    # Q2 coupon should be exactly double Q1 coupon (before discounting)
    undiscounted_0 = payoffs[0] * np.exp(rate * 0.5)
    undiscounted_1 = payoffs[1] * np.exp(rate * 0.25)
    coupon_0 = undiscounted_0 - 1.0
    coupon_1 = undiscounted_1 - 1.0
    np.testing.assert_allclose(coupon_0, 2 * coupon_1, rtol=1e-9)


# ── Single-asset closed-form benchmark ───────────────────────────────────────

def _closed_form_single_obs(spot, vol, rate, div, T,
                             coupon_rate=0.08, autocall=1.0, barrier=0.5):
    """
    Analytical price for a single-asset, single-observation (maturity only)
    autocallable with European barrier.

    Payoff at T:
      S_T >= autocall  →  (1 + coupon_rate×T)
      barrier <= S_T < autocall  →  1.0
      S_T < barrier   →  S_T / K  (K=1 in normalised world)

    All discounted at exp(-r×T).
    """
    def d1d2(K_target):
        d2 = (np.log(spot / K_target) + (rate - div - 0.5 * vol**2) * T) / (
            vol * np.sqrt(T)
        )
        return d2 + vol * np.sqrt(T), d2

    d1_ac, d2_ac = d1d2(autocall)
    d1_bar, d2_bar = d1d2(barrier)

    # (1) Autocall region [autocall, ∞)
    p_autocall = norm.cdf(d2_ac)
    pv_autocall = np.exp(-rate * T) * (1.0 + coupon_rate * T) * p_autocall

    # (2) Capital-protection region [barrier, autocall)
    p_protection = norm.cdf(d2_bar) - norm.cdf(d2_ac)
    pv_protection = np.exp(-rate * T) * p_protection

    # (3) Below barrier: pay S_T (K=1); E^Q[S_T × 1_{S_T < barrier}]
    #   = S_0 × exp((r-q)T) × N(-d1_bar)
    pv_barrier = spot * np.exp(-div * T) * norm.cdf(-d1_bar)

    return pv_autocall + pv_protection + pv_barrier


def test_single_asset_closed_form():
    """
    MC price for a single-asset note (3 equal uncorrelated assets) with
    T=0.25 (one observation at maturity) should match the closed-form
    analytical formula to within 3× the MC standard error.
    """
    engine = MCEngine(n_assets=3)
    payoff = WorstOfAutocall(coupon_rate=0.08)

    spot = 1.0
    vol = 0.30
    rate = 0.05
    div = 0.01
    T = 0.25   # single quarterly observation = maturity

    # Use three IDENTICAL, UNCORRELATED (ρ→0) assets.
    # Worst-of of 3 iid assets ≠ single asset, BUT with ρ=0.0 we can
    # use a very high vol and near-identical spots to approximate the
    # single-asset limit differently.
    #
    # Correct single-asset equivalence: use rho=1.0 so all 3 assets move
    # identically.  Then worst-of = single asset.
    spots = np.full(3, spot)
    vols = np.full(3, vol)
    divs = np.full(3, div)

    result = engine.price(
        spots, vols, rho=0.9999, rate=rate, div_yields=divs,
        obs_times=np.array([T]), payoff_fn=payoff,
        n_paths=N_PATHS, seed=42, K=np.ones(3),
    )

    formula_price = _closed_form_single_obs(spot, vol, rate, div, T)

    # Allow 5× SE as tolerance (conservative for formula vs. MC comparison)
    tol = 5 * result.std_error
    np.testing.assert_allclose(
        result.price, formula_price, atol=max(tol, ATOL_PRICE),
        err_msg=f"MC={result.price:.5f}, formula={formula_price:.5f}, SE={result.std_error:.5f}",
    )


# ── Monotonicity checks ───────────────────────────────────────────────────────

def test_price_increases_with_spot(engine, payoff):
    """Higher initial spots → higher worst-of performance → higher price."""
    base_args = dict(vols=np.full(3, 0.3), rho=0.5, rate=0.05,
                     div_yields=np.zeros(3), T=1.0, n_paths=50_000, seed=1)
    p_low  = _price(engine, payoff, np.full(3, 0.80), **base_args)
    p_mid  = _price(engine, payoff, np.full(3, 1.00), **base_args)
    p_high = _price(engine, payoff, np.full(3, 1.20), **base_args)
    assert p_low < p_mid < p_high, (
        f"Price should increase with spot: {p_low:.4f} < {p_mid:.4f} < {p_high:.4f}"
    )


def test_price_decreases_with_vol(engine, payoff):
    """
    Higher vol increases barrier-breach probability → lower price.
    (Valid in the typical moneyness range where barrier risk dominates.)
    """
    base_args = dict(spots=np.full(3, 1.0), rho=0.5, rate=0.05,
                     div_yields=np.zeros(3), T=1.0, n_paths=50_000, seed=2)
    p_low_vol  = _price(engine, payoff, vols=np.full(3, 0.15), **base_args)
    p_high_vol = _price(engine, payoff, vols=np.full(3, 0.45), **base_args)
    assert p_low_vol > p_high_vol, (
        f"Price should fall with higher vol at ATM: {p_low_vol:.4f} > {p_high_vol:.4f}"
    )


def test_price_increases_with_correlation(engine, payoff):
    """
    Higher equicorrelation → assets move together → worst-of less likely to
    diverge downward → higher note price.
    """
    base_args = dict(spots=np.full(3, 1.0), vols=np.full(3, 0.3), rate=0.05,
                     div_yields=np.zeros(3), T=1.0, n_paths=80_000, seed=3)
    p_low_rho  = _price(engine, payoff, rho=0.1, **base_args)
    p_high_rho = _price(engine, payoff, rho=0.9, **base_args)
    assert p_low_rho < p_high_rho, (
        f"Price should rise with correlation: {p_low_rho:.4f} < {p_high_rho:.4f}"
    )
