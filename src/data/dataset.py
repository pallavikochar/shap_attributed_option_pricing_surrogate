"""
Dataset generation: sample inputs → price via MC → cache to disk.

Each call to generate_dataset() prices n_samples autocallable notes via
the MC engine (10k paths per note by default) and caches (X, y) arrays
plus train/val/test split indices to a .npz file.

The cache avoids re-running expensive MC on re-runs; delete the .npz to
force regeneration.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.pricer.mc_engine import MCEngine
from src.pricer.payoff import WorstOfAutocall
from src.data.sampler import (
    SamplingBounds,
    sample_inputs,
    sample_stress_deep_barrier,
    sample_stress_high_correlation,
    unpack_row,
    FEATURE_NAMES,
)


def _price_row(
    row: np.ndarray,
    engine: MCEngine,
    payoff: WorstOfAutocall,
    n_paths: int,
    seed: int,
) -> float:
    params = unpack_row(row)
    obs_times = payoff.make_obs_times(params["T"])
    K = np.ones(engine.n_assets, dtype=np.float64)
    result = engine.price(
        params["spots"], params["vols"], params["rho"],
        params["rate"], params["div_yields"],
        obs_times, payoff,
        n_paths=n_paths, seed=seed, K=K,
    )
    return result.price


def generate_dataset(
    n_samples: int = 50_000,
    n_paths_per_sample: int = 10_000,
    sampling_seed: int = 123,
    mc_seed: int = 42,
    test_fraction: float = 0.15,
    val_fraction: float = 0.05,
    cache_path: str | Path = "data/dataset.npz",
    n_stress_deep: int = 2_000,
    n_stress_corr: int = 2_000,
    force_regenerate: bool = False,
    coupon_rate: float = 0.08,
    autocall_level: float = 1.0,
    barrier: float = 0.5,
    coupon_freq: float = 0.25,
    n_assets: int = 3,
    bounds: SamplingBounds | None = None,
) -> dict:
    """
    Generate (or load from cache) the full labeled dataset.

    Returns
    -------
    dict with keys:
        X_train, y_train   – training set
        X_val,   y_val     – validation set
        X_test,  y_test    – held-out test set
        X_stress_barrier   – deep-barrier stress slice
        y_stress_barrier
        X_stress_corr      – high-correlation stress slice
        y_stress_corr
        feature_names      – list[str] of column names
        timing             – dict with generation timing info
    """
    cache_path = Path(cache_path)

    if cache_path.exists() and not force_regenerate:
        print(f"Loading cached dataset from {cache_path}")
        return _load_cache(cache_path)

    print(f"Generating dataset: {n_samples} samples × {n_paths_per_sample} MC paths")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    engine = MCEngine(n_assets=n_assets)
    payoff = WorstOfAutocall(
        coupon_rate=coupon_rate,
        autocall_level=autocall_level,
        barrier=barrier,
        coupon_freq=coupon_freq,
    )

    # ── Main dataset ──────────────────────────────────────────────────────
    X = sample_inputs(n_samples, seed=sampling_seed, bounds=bounds)
    y = np.empty(n_samples, dtype=np.float64)

    t0 = time.time()
    for i in tqdm(range(n_samples), desc="Pricing", unit="sample"):
        y[i] = _price_row(X[i], engine, payoff, n_paths_per_sample,
                          seed=mc_seed + i)   # vary seed per sample
    main_elapsed = time.time() - t0
    print(f"Main dataset: {main_elapsed:.1f}s ({main_elapsed / n_samples * 1000:.1f} ms/sample)")

    # ── Train/val/test split ──────────────────────────────────────────────
    rng = np.random.default_rng(sampling_seed)
    idx = rng.permutation(n_samples)

    n_test = int(n_samples * test_fraction)
    n_val  = int(n_samples * val_fraction)
    n_train = n_samples - n_test - n_val

    idx_train = idx[:n_train]
    idx_val   = idx[n_train:n_train + n_val]
    idx_test  = idx[n_train + n_val:]

    # ── Stress slices ─────────────────────────────────────────────────────
    print(f"Pricing {n_stress_deep} deep-barrier stress samples …")
    X_sb = sample_stress_deep_barrier(n_stress_deep, seed=sampling_seed + 1)
    y_sb = np.array([
        _price_row(X_sb[i], engine, payoff, n_paths_per_sample,
                   seed=mc_seed + n_samples + i)
        for i in tqdm(range(n_stress_deep), desc="Stress (barrier)", unit="sample")
    ])

    print(f"Pricing {n_stress_corr} high-correlation stress samples …")
    X_sc = sample_stress_high_correlation(n_stress_corr, seed=sampling_seed + 2)
    y_sc = np.array([
        _price_row(X_sc[i], engine, payoff, n_paths_per_sample,
                   seed=mc_seed + n_samples + n_stress_deep + i)
        for i in tqdm(range(n_stress_corr), desc="Stress (corr)", unit="sample")
    ])

    # ── Cache ─────────────────────────────────────────────────────────────
    np.savez_compressed(
        cache_path,
        X=X, y=y,
        idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
        X_stress_barrier=X_sb, y_stress_barrier=y_sb,
        X_stress_corr=X_sc,    y_stress_corr=y_sc,
        feature_names=np.array(FEATURE_NAMES),
        timing=np.array([main_elapsed]),
    )
    print(f"Dataset saved to {cache_path}")

    return _build_result(X, y, idx_train, idx_val, idx_test,
                         X_sb, y_sb, X_sc, y_sc, main_elapsed)


def _load_cache(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    X, y = data["X"], data["y"]
    idx_train, idx_val, idx_test = data["idx_train"], data["idx_val"], data["idx_test"]
    X_sb, y_sb = data["X_stress_barrier"], data["y_stress_barrier"]
    X_sc, y_sc = data["X_stress_corr"],    data["y_stress_corr"]
    elapsed = float(data["timing"][0])
    return _build_result(X, y, idx_train, idx_val, idx_test,
                         X_sb, y_sb, X_sc, y_sc, elapsed)


def _build_result(X, y, idx_train, idx_val, idx_test,
                  X_sb, y_sb, X_sc, y_sc, elapsed) -> dict:
    return {
        "X_train": X[idx_train], "y_train": y[idx_train],
        "X_val":   X[idx_val],   "y_val":   y[idx_val],
        "X_test":  X[idx_test],  "y_test":  y[idx_test],
        "X_stress_barrier": X_sb, "y_stress_barrier": y_sb,
        "X_stress_corr":    X_sc, "y_stress_corr":    y_sc,
        "feature_names": FEATURE_NAMES,
        "timing": {"main_elapsed_s": elapsed},
    }
