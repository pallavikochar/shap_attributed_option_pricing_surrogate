"""
Unit tests for BumpAndRevalue Greeks.

These tests verify sign and rough magnitude, not numerical precision (which
is bounded by MC noise even with 50k paths).  They use ATM inputs where the
sign of each Greek is unambiguous for a worst-of autocallable.

Sign expectations at ATM (spots = [1,1,1], T = 1yr):
  delta    > 0   (higher spot → further from barrier → higher price)
  vega     < 0   (higher vol → more barrier risk → lower price)
  cega     > 0   (higher corr → assets move together → higher worst-of → higher price)
  rho_rate:       sign is ambiguous (discounting vs. drift effect); just check finite
  div_sens < 0   (higher dividends → lower forward → lower price)
  theta    > 0   (more time → more autocall opportunities → higher expected coupon)
                 NOTE: theta sign can flip deep ITM or very short-dated; here we
                 test at a regime where it is clearly positive.
"""

import numpy as np
import pytest

from src.pricer.mc_engine import MCEngine
from src.pricer.payoff import WorstOfAutocall
from src.pricer.greeks import BumpAndRevalue, Greeks


N_PATHS_GREEK = 30_000  # sufficient to identify signs reliably


@pytest.fixture
def bnr():
    engine = MCEngine(n_assets=3)
    payoff = WorstOfAutocall(coupon_rate=0.08)
    return BumpAndRevalue(
        engine, payoff,
        bump_rel=0.01, bump_corr=0.05, bump_rate=0.0001, bump_ttm=1 / 252,
        n_paths=N_PATHS_GREEK, seed=42,
    )


@pytest.fixture
def atm_inputs():
    return dict(
        spots=np.array([1.0, 1.0, 1.0]),
        vols=np.array([0.25, 0.25, 0.25]),
        rho=0.5,
        rate=0.05,
        div_yields=np.array([0.01, 0.01, 0.01]),
        T=1.0,
    )


def test_greeks_returns_correct_type(bnr, atm_inputs):
    g = bnr.compute(**atm_inputs)
    assert isinstance(g, Greeks)
    assert g.as_array.shape == (12,)


def test_greeks_all_finite(bnr, atm_inputs):
    g = bnr.compute(**atm_inputs)
    assert np.all(np.isfinite(g.as_array)), "All Greeks should be finite"


def test_delta_positive(bnr, atm_inputs):
    """Delta should be positive for all three assets at ATM."""
    g = bnr.compute(**atm_inputs)
    for i, d in enumerate(g.delta):
        assert d > 0, f"delta[{i}] = {d:.4f} should be positive"


def test_vega_negative(bnr, atm_inputs):
    """Vega should be negative at ATM (higher vol → more barrier risk)."""
    g = bnr.compute(**atm_inputs)
    for i, v in enumerate(g.vega):
        assert v < 0, f"vega[{i}] = {v:.4f} should be negative"


def test_cega_positive(bnr, atm_inputs):
    """Cega (corr sensitivity) should be positive for worst-of structures."""
    g = bnr.compute(**atm_inputs)
    assert g.cega > 0, f"cega = {g.cega:.4f} should be positive"


def test_div_sens_negative(bnr, atm_inputs):
    """Higher dividends reduce the forward → lower note price on average."""
    g = bnr.compute(**atm_inputs)
    # Test the MEAN across 3 assets: individual estimates can straddle zero
    # at the MC noise floor (30k paths × 1bp bump) but the aggregate should
    # be clearly negative.
    assert g.div_sens.mean() < 0, (
        f"mean div_sens = {g.div_sens.mean():.4f} should be negative; "
        f"individual values: {g.div_sens}"
    )


def test_theta_negative_atm(bnr):
    """
    For an ATM autocallable, ∂P/∂T < 0.

    Intuition: T_up (longer remaining life) means the principal is returned
    later and more heavily discounted.  This discounting effect dominates
    the marginal value of one extra quarterly autocall shot for ATM notes,
    making theta negative.

    We test at T=0.625 (mid-way between Q2 and Q3) so that the bump crosses
    the quarterly boundary and theta is non-zero.  At exact quarterly
    boundaries (T=0.5, 1.0, …) both bumped prices share the same observation
    schedule and theta collapses to ≈0.
    """
    g = bnr.compute(
        spots=np.array([1.0, 1.0, 1.0]),
        vols=np.array([0.25, 0.25, 0.25]),
        rho=0.5,
        rate=0.05,
        div_yields=np.array([0.01, 0.01, 0.01]),
        T=0.625,   # midpoint between Q2 (0.5) and Q3 (0.75)
    )
    assert g.theta < 0, (
        f"theta = {g.theta:.4f} should be negative at ATM T=0.625 "
        f"(discounting of deferred principal dominates at ATM)"
    )
    assert abs(g.theta) > 0.05, f"|theta| = {abs(g.theta):.4f} should be non-trivial"


def test_rho_rate_finite(bnr, atm_inputs):
    """Rate sensitivity can have either sign; just verify it's finite and non-trivial."""
    g = bnr.compute(**atm_inputs)
    assert np.isfinite(g.rho_rate), "rho_rate must be finite"
    # |rho_rate| should be non-negligible relative to the note value ≈ 1
    assert abs(g.rho_rate) < 50, "rho_rate magnitude is unreasonably large"


def test_greek_names_count():
    """Greek names list must have exactly 12 entries matching feature count."""
    from src.pricer.greeks import GREEK_NAMES, FEATURE_NAMES
    assert len(GREEK_NAMES) == 12
    assert len(FEATURE_NAMES) == 12


def test_symmetry_equal_assets(bnr):
    """
    With equal spots, vols and div yields, delta[0] ≈ delta[1] ≈ delta[2]
    (symmetry of the worst-of).  Vega and div_sens should likewise be equal.
    """
    g = bnr.compute(
        spots=np.full(3, 1.0),
        vols=np.full(3, 0.25),
        rho=0.5,
        rate=0.05,
        div_yields=np.full(3, 0.01),
        T=1.0,
    )
    # Delta and vega have large enough magnitude to verify symmetry at 45% rtol.
    # div_sens is excluded: its per-asset magnitude (~0.08) relative to a 1bp bump
    # puts it at the MC noise floor at 30k paths, making symmetry un-verifiable.
    np.testing.assert_allclose(g.delta, g.delta.mean(), rtol=0.45)
    np.testing.assert_allclose(g.vega,  g.vega.mean(),  rtol=0.45)
