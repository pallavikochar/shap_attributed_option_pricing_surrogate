"""
run_all.py — single-command pipeline entry point.

Usage:
    python run_all.py                     # full pipeline with config.yaml defaults
    python run_all.py --config config.yaml
    python run_all.py --stage data        # only generate dataset
    python run_all.py --stage train       # dataset must already exist
    python run_all.py --stage shap        # model must already be trained
    python run_all.py --stage validate    # SHAP + Greeks must already exist

Stages (in order):
  1. data      – sample inputs, price via MC, cache to data/dataset.npz
  2. train     – train surrogate NN, report accuracy + speed-up
  3. greeks    – compute bump-and-revalue Greeks on test subset
  4. shap      – compute DeepSHAP attributions on test subset
  5. validate  – compare SHAP vs. Greeks, produce all plots
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Stage 1: Data ─────────────────────────────────────────────────────────────

def stage_data(cfg: dict) -> dict:
    from src.data.dataset import generate_dataset
    from src.data.sampler import SamplingBounds

    s = cfg["sampling"]
    bounds = SamplingBounds(
        spot_low=s["moneyness"]["low"],   spot_high=s["moneyness"]["high"],
        vol_low=s["vol"]["low"],          vol_high=s["vol"]["high"],
        rho_low=s["correlation"]["low"],  rho_high=s["correlation"]["high"],
        rate_low=s["rate"]["low"],        rate_high=s["rate"]["high"],
        div_low=s["dividend_yield"]["low"],div_high=s["dividend_yield"]["high"],
        ttm_low=s["ttm"]["low"],          ttm_high=s["ttm"]["high"],
    )
    p = cfg["product"]
    return generate_dataset(
        n_samples=s["n_samples"],
        n_paths_per_sample=cfg["mc"]["n_paths_train"],
        sampling_seed=s["seed"],
        mc_seed=cfg["mc"]["seed"],
        test_fraction=cfg["data"]["test_fraction"],
        val_fraction=cfg["data"]["val_fraction"],
        cache_path=cfg["data"]["cache_path"],
        coupon_rate=p["coupon_rate"],
        autocall_level=p["autocall_level"],
        barrier=p["barrier"],
        coupon_freq=p["coupon_freq"],
        n_assets=p["n_assets"],
        bounds=bounds,
    )


# ── Stage 2: Train ─────────────────────────────────────────────────────────────

def stage_train(cfg: dict, dataset: dict) -> tuple:
    from src.model.train import train_model, evaluate_model, benchmark_speedup
    from src.pricer.mc_engine import MCEngine
    from src.pricer.payoff import WorstOfAutocall

    m = cfg["model"]
    model, history = train_model(
        dataset["X_train"], dataset["y_train"],
        dataset["X_val"],   dataset["y_val"],
        hidden_dims=m["hidden_dims"],
        dropout=m.get("dropout", 0.0),
        lr=m["lr"],
        batch_size=m["batch_size"],
        epochs=m["epochs"],
        patience=m["patience"],
        seed=m["seed"],
        checkpoint_path=m["checkpoint_path"],
    )

    metrics = evaluate_model(model, dataset["X_test"], dataset["y_test"])
    print("\n── Test set accuracy ───────────────────────────────────────────")
    print(f"  Median APE:     {metrics['median_ape_pct']:.3f}%")
    print(f"  95th-pct APE:   {metrics['p95_ape_pct']:.3f}%")
    print(f"  RMSE:           {metrics['rmse']:.6f}")

    # Speed benchmark
    p = cfg["product"]
    engine = MCEngine(n_assets=p["n_assets"])
    payoff = WorstOfAutocall(
        coupon_rate=p["coupon_rate"], autocall_level=p["autocall_level"],
        barrier=p["barrier"], coupon_freq=p["coupon_freq"],
    )
    speed = benchmark_speedup(
        model, dataset["X_test"][:500], engine, payoff,
        n_paths_mc=cfg["mc"]["n_paths_train"], seed=cfg["mc"]["seed"],
    )
    print(f"\n── Speed benchmark ─────────────────────────────────────────────")
    print(f"  Surrogate:  {speed['surrogate_ms_per_sample']:.4f} ms/sample")
    print(f"  MC (10k):   {speed['mc_ms_per_sample']:.1f} ms/sample")
    print(f"  Speed-up:   {speed['speedup_factor']:.0f}×")

    # Stress set accuracy
    for label in ("barrier", "corr"):
        key_X, key_y = f"X_stress_{label}", f"y_stress_{label}"
        if key_X in dataset:
            m_stress = evaluate_model(model, dataset[key_X], dataset[key_y])
            print(f"\n── Stress ({label}) accuracy ──────────────────────────────────")
            print(f"  Median APE: {m_stress['median_ape_pct']:.3f}%  |  "
                  f"95th-pct: {m_stress['p95_ape_pct']:.3f}%")

    return model, metrics, speed, history


# ── Stage 3: Greeks ────────────────────────────────────────────────────────────

def stage_greeks(cfg: dict, dataset: dict) -> np.ndarray:
    from src.pricer.mc_engine import MCEngine
    from src.pricer.payoff import WorstOfAutocall
    from src.pricer.greeks import BumpAndRevalue
    from src.validate.comparison import compute_greeks_batch
    from tqdm import tqdm

    gk_cfg = cfg["greeks"]
    p = cfg["product"]
    engine = MCEngine(n_assets=p["n_assets"])
    payoff = WorstOfAutocall(
        coupon_rate=p["coupon_rate"], autocall_level=p["autocall_level"],
        barrier=p["barrier"], coupon_freq=p["coupon_freq"],
    )
    bnr = BumpAndRevalue(
        engine, payoff,
        bump_rel=gk_cfg["bump_rel"],
        bump_corr=gk_cfg["bump_corr"],
        bump_rate=gk_cfg["bump_rate"],
        bump_ttm=gk_cfg["bump_ttm"],
        n_paths=cfg["mc"]["n_paths_greeks"],
        seed=cfg["mc"]["seed"],
    )

    rng = np.random.default_rng(gk_cfg["seed"])
    n_greek = gk_cfg["n_samples"]
    idx = rng.choice(len(dataset["X_test"]), size=n_greek, replace=False)
    X_sub = dataset["X_test"][idx]

    print(f"\nComputing Greeks for {n_greek} samples …")
    G = compute_greeks_batch(X_sub, bnr)

    out_path = Path(gk_cfg["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, greeks=G, X=X_sub, idx_in_test=idx)
    print(f"Greeks saved to {out_path}")
    return G, X_sub


# ── Stage 4: SHAP ─────────────────────────────────────────────────────────────

def stage_shap(cfg: dict, model, dataset: dict) -> tuple:
    from src.explain.shap_layer import (
        compute_shap_values, save_shap, global_importance, representative_samples,
    )

    sh_cfg = cfg["shap"]
    rng = np.random.default_rng(42)

    # Background: random subset of training set
    bg_idx = rng.choice(len(dataset["X_train"]), size=sh_cfg["n_background"], replace=False)
    X_bg = dataset["X_train"][bg_idx]

    # Explain subset of test set
    ex_idx = rng.choice(len(dataset["X_test"]), size=sh_cfg["n_explain"], replace=False)
    X_ex = dataset["X_test"][ex_idx]
    y_ex = dataset["y_test"][ex_idx]

    print(f"\nComputing DeepSHAP for {sh_cfg['n_explain']} samples …")
    shap_vals = compute_shap_values(model, X_bg, X_ex)
    save_shap(shap_vals, X_ex, y_ex, sh_cfg["output_path"])

    return shap_vals, X_ex, y_ex


# ── Stage 5: Validate ─────────────────────────────────────────────────────────

def stage_validate(
    cfg: dict,
    model,
    shap_vals: np.ndarray,
    X_shap: np.ndarray,
    y_shap: np.ndarray,
    dataset: dict,
) -> None:
    from src.validate.comparison import (
        run_validation, save_validation_results, per_sample_spearman,
    )
    from src.validate import plots

    gk_path = Path(cfg["greeks"]["output_path"])
    if not gk_path.exists():
        raise FileNotFoundError(
            f"Greeks file not found at {gk_path}. Run --stage greeks first."
        )
    gk_data = np.load(gk_path)
    G_full  = gk_data["greeks"]       # (n_greek, 12)
    X_greek = gk_data["X"]

    # Use only the samples present in BOTH the SHAP set and the Greek set.
    # Simplest approach: use the Greek subset as the validation set (it's
    # already a random test-set subset).
    # For the SHAP vs Greek comparison, recompute SHAP on the same points.
    from src.explain.shap_layer import compute_shap_values, representative_samples
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(dataset["X_train"]), size=cfg["shap"]["n_background"], replace=False)
    X_bg = dataset["X_train"][bg_idx]

    print("\nRecomputing SHAP on Greek evaluation points …")
    shap_on_greek = compute_shap_values(model, X_bg, X_greek)

    results = run_validation(shap_on_greek, X_greek, G_full)
    save_validation_results(results, cfg["validate"]["spearman_output"])

    print("\n── Validation results ──────────────────────────────────────────")
    print(f"  Global Spearman ρ (SHAP vs |Greek|):  {results['global_spearman']:.4f}")
    print(f"  Per-sample Spearman median:            {results['per_sample_spearman_median']:.4f}")
    print(f"  Top-feature match rate:                {results['top_feature_match_rate']:.3f}")
    print(f"  Sign agreement (key features):")
    for feat, val in results["sign_agreement"].items():
        print(f"    {feat:<12}: {val:.3f}")

    # ── Plots ──────────────────────────────────────────────────────────────
    out = cfg["validate"]["output_dir"]
    gshap = np.array(results["global_shap_importance"])
    ggk   = np.array(results["global_greek_magnitude"])

    plots.plot_shap_vs_greeks(gshap, ggk, output_path=f"{out}/shap_vs_greeks.png")
    plots.plot_shap_greek_scatter(gshap, ggk, output_path=f"{out}/shap_greek_scatter.png")

    ps = per_sample_spearman(shap_on_greek, G_full)
    plots.plot_per_sample_spearman(ps, output_path=f"{out}/per_sample_spearman.png")

    plots.plot_sign_agreement(results["sign_agreement"],
                              output_path=f"{out}/sign_agreement.png")

    # Accuracy scatter
    y_pred = model.predict_numpy(dataset["X_test"])
    plots.plot_accuracy_scatter(dataset["y_test"], y_pred,
                                output_path=f"{out}/accuracy_scatter.png")

    # Local SHAP for three representative notes
    rep = representative_samples(X_shap, y_shap)
    expected_val = float(model.predict_numpy(dataset["X_train"][:500]).mean())
    for label, idx in rep.items():
        plots.plot_local_shap(
            shap_vals[idx], X_shap[idx], expected_val,
            title=f"Local SHAP — {label} note",
            output_path=f"{out}/local_shap_{label}.png",
        )

    print(f"\nAll plots saved to {out}/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="SHAP Autocallable Surrogate Pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--stage", default="all",
                        choices=["all", "data", "train", "greeks", "shap", "validate"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    t_start = time.time()

    if args.stage in ("all", "data"):
        print("=" * 60)
        print("STAGE 1: Dataset generation")
        print("=" * 60)
        dataset = stage_data(cfg)
    else:
        from src.data.dataset import _load_cache
        dataset = _load_cache(Path(cfg["data"]["cache_path"]))

    needs_model = args.stage in ("all", "train", "shap", "validate")

    if args.stage in ("all", "train"):
        print("\n" + "=" * 60)
        print("STAGE 2: Surrogate training")
        print("=" * 60)
        model, metrics, speed, history = stage_train(cfg, dataset)
    elif needs_model:
        from src.model.network import PricingNet
        ckpt = cfg["model"]["checkpoint_path"]
        mean = dataset["X_train"].mean(axis=0).astype(np.float32)
        std  = dataset["X_train"].std(axis=0).astype(np.float32)
        std  = np.where(std == 0, 1.0, std)
        model = PricingNet(mean, std, hidden_dims=cfg["model"]["hidden_dims"])
        model.load_state_dict(torch.load(ckpt, weights_only=True))
        model.eval()
        print(f"Loaded model from {ckpt}")
    else:
        model = None

    if args.stage in ("all", "greeks"):
        print("\n" + "=" * 60)
        print("STAGE 3: Bump-and-revalue Greeks")
        print("=" * 60)
        G, X_greek = stage_greeks(cfg, dataset)

    shap_vals = X_shap = y_shap = None
    if args.stage in ("all", "shap"):
        print("\n" + "=" * 60)
        print("STAGE 4: DeepSHAP attributions")
        print("=" * 60)
        shap_vals, X_shap, y_shap = stage_shap(cfg, model, dataset)

    if args.stage in ("all", "validate"):
        if shap_vals is None:
            sh_data = np.load(cfg["shap"]["output_path"], allow_pickle=True)
            shap_vals = sh_data["shap_values"]
            X_shap    = sh_data["X_explain"]
            y_shap    = sh_data["y_explain"]
        print("\n" + "=" * 60)
        print("STAGE 5: SHAP vs. Greeks validation")
        print("=" * 60)
        stage_validate(cfg, model, shap_vals, X_shap, y_shap, dataset)

    elapsed = time.time() - t_start
    print(f"\nPipeline complete in {elapsed / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
