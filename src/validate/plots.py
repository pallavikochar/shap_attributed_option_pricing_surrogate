"""
Visualisation for the SHAP-vs-Greeks validation.

Key plots:
  1. Money shot: SHAP global importance vs. |Greek| per feature (scatter + bar)
  2. Rank correlation heatmap: per-sample Spearman distribution
  3. Local SHAP waterfall for three representative notes
  4. Surrogate accuracy: predicted vs. actual price scatter
  5. MC convergence curve
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

from src.data.sampler import FEATURE_NAMES
from src.pricer.greeks import GREEK_NAMES

_STYLE = "seaborn-v0_8-whitegrid"
_DPI = 150
_FIG_W = 10


def _save(fig: plt.Figure, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ── 1. Money shot: SHAP importance vs. |Greek| ───────────────────────────────

def plot_shap_vs_greeks(
    global_shap: np.ndarray,     # (12,) mean |SHAP|
    global_gk:   np.ndarray,     # (12,) mean |Greek|
    feature_names: list[str] | None = None,
    output_path: str | Path = "data/plots/shap_vs_greeks.png",
) -> None:
    """
    Side-by-side bar chart: SHAP global importance (left) and |Greek| (right),
    features sorted by |Greek| magnitude.  This is the headline plot.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    # Normalise both to [0, 1] for visual comparison
    shap_norm = global_shap / (global_shap.max() + 1e-12)
    gk_norm   = global_gk   / (global_gk.max()   + 1e-12)

    order = np.argsort(gk_norm)[::-1]
    names_ord = [feature_names[i] for i in order]

    x = np.arange(len(order))
    width = 0.38

    with plt.style.context(_STYLE):
        fig, ax = plt.subplots(figsize=(_FIG_W, 5))
        bars_gk   = ax.bar(x - width / 2, gk_norm[order],   width, label="|Greek| (MC bump-revalue)", color="#2166ac", alpha=0.85)
        bars_shap = ax.bar(x + width / 2, shap_norm[order], width, label="SHAP global importance",    color="#d6604d", alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(names_ord, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Normalised importance", fontsize=10)
        ax.set_title("SHAP Feature Importance vs. Financial Greeks\n"
                     "(both normalised to [0,1] by their respective max)", fontsize=11)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.15)

        # Annotate Spearman ρ
        from scipy.stats import spearmanr
        rho, _ = spearmanr(global_shap, global_gk)
        ax.text(0.98, 0.97, f"Spearman ρ = {rho:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    _save(fig, output_path)


# ── 2. SHAP importance vs. |Greek| scatter ───────────────────────────────────

def plot_shap_greek_scatter(
    global_shap: np.ndarray,
    global_gk:   np.ndarray,
    feature_names: list[str] | None = None,
    output_path: str | Path = "data/plots/shap_greek_scatter.png",
) -> None:
    """
    Scatter plot with each feature as a labelled point.
    Ideal result: points cluster along the diagonal.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    shap_norm = global_shap / (global_shap.max() + 1e-12)
    gk_norm   = global_gk   / (global_gk.max()   + 1e-12)

    with plt.style.context(_STYLE):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(gk_norm, shap_norm, s=80, color="#2166ac", zorder=3)

        for i, name in enumerate(feature_names):
            ax.annotate(name, (gk_norm[i], shap_norm[i]),
                        textcoords="offset points", xytext=(5, 3),
                        fontsize=8, color="#333333")

        # Identity line
        lim = max(gk_norm.max(), shap_norm.max()) * 1.1
        ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.4, label="Perfect agreement")
        ax.set_xlim(-0.05, lim)
        ax.set_ylim(-0.05, lim)
        ax.set_xlabel("Normalised |Greek|",           fontsize=10)
        ax.set_ylabel("Normalised SHAP importance",   fontsize=10)
        ax.set_title("SHAP vs. Greeks (per feature)", fontsize=11)
        ax.legend(fontsize=9)

    _save(fig, output_path)


# ── 3. Per-sample Spearman distribution ──────────────────────────────────────

def plot_per_sample_spearman(
    spearman_values: np.ndarray,
    output_path: str | Path = "data/plots/per_sample_spearman.png",
) -> None:
    valid = spearman_values[~np.isnan(spearman_values)]
    with plt.style.context(_STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(valid, bins=40, color="#2166ac", alpha=0.75, edgecolor="white")
        ax.axvline(np.median(valid), color="#d6604d", lw=2,
                   label=f"Median = {np.median(valid):.3f}")
        ax.axvline(np.mean(valid), color="#4dac26", lw=2, ls="--",
                   label=f"Mean = {np.mean(valid):.3f}")
        ax.set_xlabel("Per-sample Spearman ρ (|SHAP| vs |Greek|)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title("Distribution of Per-sample Rank Correlations", fontsize=11)
        ax.legend(fontsize=9)
    _save(fig, output_path)


# ── 4. Surrogate accuracy scatter ────────────────────────────────────────────

def plot_accuracy_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path = "data/plots/accuracy_scatter.png",
) -> None:
    ape = np.abs(y_pred - y_true) / np.abs(y_true) * 100

    with plt.style.context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(_FIG_W, 4))

        # Scatter
        ax = axes[0]
        ax.scatter(y_true, y_pred, s=4, alpha=0.3, color="#2166ac", rasterized=True)
        lo, hi = y_true.min(), y_true.max()
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect fit")
        ax.set_xlabel("MC price (ground truth)", fontsize=10)
        ax.set_ylabel("Surrogate price",         fontsize=10)
        ax.set_title(f"Surrogate vs. MC  (n={len(y_true):,})", fontsize=11)
        ax.legend(fontsize=9)

        # APE distribution
        ax = axes[1]
        ax.hist(np.clip(ape, 0, 10), bins=60, color="#d6604d", alpha=0.75, edgecolor="white")
        ax.axvline(np.median(ape), color="k", lw=2,
                   label=f"Median APE = {np.median(ape):.2f}%")
        ax.axvline(np.percentile(ape, 95), color="#333333", lw=2, ls="--",
                   label=f"95th-pct APE = {np.percentile(ape, 95):.2f}%")
        ax.set_xlabel("Absolute % error  (clipped at 10%)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title("Pricing Error Distribution", fontsize=11)
        ax.legend(fontsize=9)

        fig.tight_layout()
    _save(fig, output_path)


# ── 5. MC convergence curve ───────────────────────────────────────────────────

def plot_convergence(
    results,   # list[PriceResult]
    output_path: str | Path = "data/plots/mc_convergence.png",
) -> None:
    n_paths = [r.n_paths   for r in results]
    prices  = [r.price     for r in results]
    ses     = [r.std_error for r in results]
    prices  = np.array(prices)
    ses     = np.array(ses)

    with plt.style.context(_STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(n_paths, prices, "o-", color="#2166ac", lw=2, ms=6, label="Price")
        ax.fill_between(n_paths, prices - 1.96 * ses, prices + 1.96 * ses,
                        alpha=0.25, color="#2166ac", label="95% CI")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{int(v):,}"
        ))
        ax.set_xlabel("Number of MC paths (log scale)", fontsize=10)
        ax.set_ylabel("Note price (normalised)",         fontsize=10)
        ax.set_title("MC Convergence: Price vs. Path Count", fontsize=11)
        ax.legend(fontsize=9)
    _save(fig, output_path)


# ── 6. Local SHAP waterfall ───────────────────────────────────────────────────

def plot_local_shap(
    shap_row: np.ndarray,     # (12,) SHAP values for one sample
    x_row: np.ndarray,        # (12,) feature values for the same sample
    expected_value: float,
    feature_names: list[str] | None = None,
    title: str = "Local SHAP Waterfall",
    output_path: str | Path = "data/plots/local_shap.png",
) -> None:
    if feature_names is None:
        feature_names = FEATURE_NAMES

    order = np.argsort(np.abs(shap_row))[::-1]
    names_ord  = [f"{feature_names[i]}={x_row[i]:.3f}" for i in order]
    shap_ord   = shap_row[order]

    colors = ["#d6604d" if v > 0 else "#2166ac" for v in shap_ord]

    with plt.style.context(_STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        y_pos = np.arange(len(order))
        ax.barh(y_pos, shap_ord, color=colors, alpha=0.85, edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names_ord, fontsize=9)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("SHAP value (impact on price)", fontsize=10)
        ax.set_title(f"{title}\n(base value = {expected_value:.4f})", fontsize=11)
    _save(fig, output_path)


# ── 7. Sign agreement bar chart ──────────────────────────────────────────────

def plot_sign_agreement(
    sign_agreement: dict[str, float],
    output_path: str | Path = "data/plots/sign_agreement.png",
) -> None:
    names  = list(sign_agreement.keys())
    values = [v if not np.isnan(v) else 0.0 for v in sign_agreement.values()]

    with plt.style.context(_STYLE):
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ["#4dac26" if v >= 0.8 else "#d6604d" for v in values]
        ax.bar(names, values, color=colors, alpha=0.85, edgecolor="white")
        ax.axhline(0.5, color="k", lw=1, ls="--", alpha=0.5, label="Random (50%)")
        ax.axhline(0.8, color="k", lw=1, ls=":",  alpha=0.5, label="80% threshold")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Sign agreement fraction", fontsize=10)
        ax.set_title("SHAP Sign Agreement with Greek Sign per Feature", fontsize=11)
        ax.legend(fontsize=9)
        plt.xticks(rotation=30, ha="right", fontsize=9)
    _save(fig, output_path)
