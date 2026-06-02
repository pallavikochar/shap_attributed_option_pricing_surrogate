"""
Unit tests for MCEngine.

Covers:
 1. Determinism with a fixed seed
 2. Different seeds produce different paths
 3. GBM log-return moments (mean, variance) match theoretical values
 4. Equicorrelation structure: sample correlation ≈ configured ρ
 5. Marginal distribution: log(Sₜ/S₀) ~ N(μT, σ²T)
"""

import numpy as np
import pytest
from scipy import stats

from src.pricer.mc_engine import MCEngine


N_PATHS = 100_000   # high path count for distributional tests


@pytest.fixture
def engine():
    return MCEngine(n_assets=3)


@pytest.fixture
def base_inputs():
    return dict(
        spots=np.array([1.0, 1.0, 1.0]),
        vols=np.array([0.20, 0.25, 0.30]),
        rho=0.5,
        rate=0.05,
        div_yields=np.array([0.01, 0.02, 0.00]),
        obs_times=np.array([0.25, 0.50, 0.75, 1.00]),
        n_paths=N_PATHS,
        seed=42,
    )


# ── Determinism ───────────────────────────────────────────────────────────────

def test_same_seed_deterministic(engine, base_inputs):
    p1 = engine.simulate_at_dates(**base_inputs)
    p2 = engine.simulate_at_dates(**base_inputs)
    np.testing.assert_array_equal(p1, p2)


def test_different_seeds_differ(engine, base_inputs):
    p1 = engine.simulate_at_dates(**base_inputs)
    p2 = engine.simulate_at_dates(**{**base_inputs, "seed": 999})
    assert not np.allclose(p1, p2), "Different seeds should yield different paths"


# ── Shape & initialisation ────────────────────────────────────────────────────

def test_output_shape(engine, base_inputs):
    paths = engine.simulate_at_dates(**base_inputs)
    n_obs = len(base_inputs["obs_times"])
    assert paths.shape == (N_PATHS, n_obs, 3)


def test_paths_are_positive(engine, base_inputs):
    paths = engine.simulate_at_dates(**base_inputs)
    assert np.all(paths > 0), "All simulated prices must be positive"


# ── GBM log-return moments ────────────────────────────────────────────────────

def test_log_return_mean(engine):
    """
    Over horizon T the mean log-return should be (r - q - σ²/2) × T.
    Test asset 0 at the final observation.
    """
    T = 1.0
    spot, vol, rate, div = 1.0, 0.30, 0.05, 0.01
    obs_times = np.array([T])
    paths = engine.simulate_at_dates(
        spots=np.array([spot, spot, spot]),
        vols=np.array([vol, vol, vol]),
        rho=0.5,
        rate=rate,
        div_yields=np.array([div, div, div]),
        obs_times=obs_times,
        n_paths=N_PATHS,
        seed=7,
    )
    log_returns = np.log(paths[:, 0, 0] / spot)   # shape (N_PATHS,)
    expected_mean = (rate - div - 0.5 * vol**2) * T
    expected_std  = vol * np.sqrt(T)

    np.testing.assert_allclose(log_returns.mean(), expected_mean, atol=3 * expected_std / np.sqrt(N_PATHS))
    np.testing.assert_allclose(log_returns.std(ddof=1), expected_std, rtol=0.02)


def test_log_return_variance_scales_with_time(engine):
    """Var[log(Sₜ/S₀)] = σ² × t should hold at each observation."""
    vol = 0.25
    obs_times = np.array([0.25, 0.5, 1.0, 2.0])
    paths = engine.simulate_at_dates(
        spots=np.ones(3),
        vols=np.full(3, vol),
        rho=0.0,
        rate=0.04,
        div_yields=np.zeros(3),
        obs_times=obs_times,
        n_paths=N_PATHS,
        seed=13,
    )
    for k, t in enumerate(obs_times):
        var_k = np.log(paths[:, k, 0]).var(ddof=1)
        # log(S_t) = log(S_0) + drift*t + vol*sqrt(t)*Z
        # var[log(S_t)] = vol²*t  (drift is deterministic)
        np.testing.assert_allclose(var_k, vol**2 * t, rtol=0.03,
                                   err_msg=f"Variance mismatch at t={t}")


# ── Correlation ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_equicorrelation(engine, rho):
    """
    Sample pairwise correlation of log-returns should ≈ configured ρ.
    Uses a large path count to tighten the estimate.
    """
    T = 1.0
    paths = engine.simulate_at_dates(
        spots=np.ones(3),
        vols=np.full(3, 0.3),
        rho=rho,
        rate=0.04,
        div_yields=np.zeros(3),
        obs_times=np.array([T]),
        n_paths=N_PATHS,
        seed=21,
    )
    log_rets = np.log(paths[:, 0, :])   # (N_PATHS, 3)
    for i in range(3):
        for j in range(i + 1, 3):
            r_ij, _ = stats.pearsonr(log_rets[:, i], log_rets[:, j])
            np.testing.assert_allclose(
                r_ij, rho, atol=0.02,
                err_msg=f"Correlation mismatch (assets {i},{j}) at ρ={rho}",
            )


# ── Marginal distribution ─────────────────────────────────────────────────────

def test_marginal_lognormal(engine):
    """
    Kolmogorov–Smirnov test: S_T / S_0 ~ LogNormal(μ, σ²×T).
    p-value should exceed 0.01 (i.e., we cannot reject log-normality).
    """
    T, vol, rate, div = 1.0, 0.25, 0.05, 0.01
    paths = engine.simulate_at_dates(
        spots=np.array([2.0, 2.0, 2.0]),
        vols=np.full(3, vol),
        rho=0.5,
        rate=rate,
        div_yields=np.full(3, div),
        obs_times=np.array([T]),
        n_paths=N_PATHS,
        seed=99,
    )
    log_rets = np.log(paths[:, 0, 0] / 2.0)
    mu_theory = (rate - div - 0.5 * vol**2) * T
    sig_theory = vol * np.sqrt(T)

    # Standardise and test against N(0,1)
    z = (log_rets - mu_theory) / sig_theory
    ks_stat, p_value = stats.kstest(z, "norm")
    assert p_value > 0.01, f"KS test failed: stat={ks_stat:.4f}, p={p_value:.4f}"


# ── PriceResult helper ────────────────────────────────────────────────────────

def test_price_result_repr(engine):
    """Smoke test that PriceResult formats without error."""
    from src.pricer.mc_engine import PriceResult
    r = PriceResult(price=0.95, std_error=0.002, n_paths=10_000)
    assert "0.95" in repr(r)
    assert r.ci_95[0] < r.price < r.ci_95[1]
