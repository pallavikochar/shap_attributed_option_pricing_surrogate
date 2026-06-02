"""
SHAP attribution layer using DeepSHAP (shap.DeepExplainer).

Why DeepSHAP over KernelSHAP
-----------------------------
DeepSHAP uses backpropagation (DeepLIFT + Shapley value axioms) to compute
attributions for differentiable models.  For our PyTorch surrogate:
  - Speed: ~100-1000× faster than KernelSHAP at the same sample count.
  - No additional MC noise: KernelSHAP estimates SHAP by re-evaluating the
    model on masked inputs; DeepSHAP propagates gradients analytically.
  - Works out of the box on networks with BatchNorm + GELU.
  - Additivity: SHAP values sum exactly to (model output - expected output)
    for each sample; this property holds regardless of choice of background.

Limitation of DeepSHAP: attributions are computed relative to a background
(reference) dataset, not a single null input.  We use a 500-sample random
subset of the training data as background (the "expected value" baseline).
Results can change modestly with a different background; we document this in
the README limitations section.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import shap
import torch

from src.model.network import PricingNet
from src.data.sampler import FEATURE_NAMES


def compute_shap_values(
    model: PricingNet,
    X_background: np.ndarray,    # (n_bg, 12) background/reference set
    X_explain: np.ndarray,       # (n_explain, 12) inputs to explain
    seed: int = 0,
) -> np.ndarray:
    """
    Compute DeepSHAP attributions for X_explain relative to X_background.

    Returns
    -------
    shap_values : np.ndarray, shape (n_explain, 12)
        SHAP attribution for each (sample, feature) pair.
        Satisfies: shap_values[i].sum() ≈ model(X_explain[i]) - E[model(X_background)].
    """
    model.eval()
    torch.manual_seed(seed)

    bg_tensor = torch.tensor(X_background, dtype=torch.float32)

    # DeepExplainer wraps the model's forward pass
    explainer = shap.DeepExplainer(model, bg_tensor)

    # Compute in batches to avoid OOM on large explain sets
    batch_size = 256
    all_shap = []
    for start in range(0, len(X_explain), batch_size):
        X_batch = torch.tensor(
            X_explain[start : start + batch_size], dtype=torch.float32
        )
        sv = explainer.shap_values(X_batch)          # list or array
        if isinstance(sv, list):
            sv = sv[0]                                # single-output model
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 0]                           # (n, f, 1) → (n, f) for shap ≥ 0.46
        all_shap.append(sv)

    return np.vstack(all_shap)   # (n_explain, 12)


def global_importance(shap_values: np.ndarray) -> np.ndarray:
    """
    Global feature importance: mean |SHAP value| across the explain set.

    Returns
    -------
    importance : np.ndarray, shape (12,)
        In canonical feature order [spot1..3, vol1..3, rho, rate, div1..3, ttm].
    """
    return np.abs(shap_values).mean(axis=0)


def save_shap(
    shap_values: np.ndarray,
    X_explain: np.ndarray,
    y_explain: np.ndarray,
    path: str | Path,
    feature_names: list[str] | None = None,
) -> None:
    """Persist SHAP values, inputs, and labels to a compressed .npz archive."""
    if feature_names is None:
        feature_names = FEATURE_NAMES
    np.savez_compressed(
        path,
        shap_values=shap_values,
        X_explain=X_explain,
        y_explain=y_explain,
        feature_names=np.array(feature_names),
        global_importance=global_importance(shap_values),
    )
    print(f"SHAP values saved to {path}")


def load_shap(path: str | Path) -> dict:
    """Load persisted SHAP archive and return as a dict."""
    data = np.load(path, allow_pickle=True)
    return {
        "shap_values":       data["shap_values"],
        "X_explain":         data["X_explain"],
        "y_explain":         data["y_explain"],
        "feature_names":     list(data["feature_names"]),
        "global_importance": data["global_importance"],
    }


def representative_samples(
    X_explain: np.ndarray,
    y_explain: np.ndarray,
) -> dict[str, int]:
    """
    Return indices of three representative notes for local SHAP plots:
      - ATM:           closest to spot = [1,1,1] with medium TTM
      - near_barrier:  highest-volatility sample that is also near the barrier
      - near_autocall: highest-spot sample

    Returns dict: {label: index_into_X_explain}.
    """
    spots = X_explain[:, :3]            # columns 0-2
    mean_spot = spots.mean(axis=1)

    # ATM: mean spot closest to 1.0 with TTM in [0.75, 1.25]
    ttm = X_explain[:, 11]
    mid_ttm = (ttm >= 0.75) & (ttm <= 1.25)
    if mid_ttm.any():
        idx_atm = int(np.where(mid_ttm)[0][np.argmin(np.abs(mean_spot[mid_ttm] - 1.0))])
    else:
        idx_atm = int(np.argmin(np.abs(mean_spot - 1.0)))

    # Near barrier: mean spot in [0.50, 0.65]
    near_barrier = (mean_spot >= 0.50) & (mean_spot <= 0.65)
    if near_barrier.any():
        idx_barrier = int(np.where(near_barrier)[0][np.argmax(y_explain[near_barrier])])
    else:
        idx_barrier = int(np.argmin(mean_spot))

    # Near autocall: mean spot in [1.30, 1.40]
    near_autocall = mean_spot >= 1.30
    if near_autocall.any():
        idx_autocall = int(np.where(near_autocall)[0][0])
    else:
        idx_autocall = int(np.argmax(mean_spot))

    return {"atm": idx_atm, "near_barrier": idx_barrier, "near_autocall": idx_autocall}
