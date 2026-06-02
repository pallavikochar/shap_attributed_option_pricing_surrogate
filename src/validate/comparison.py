"""
SHAP-vs-Greeks validation: the headline deliverable.

Methodology
-----------
For each of n_samples points in the test set we have:
  a) Global SHAP importance:  E[|φᵢ|]  (mean absolute SHAP per feature)
  b) True Greek:              |∂P/∂xᵢ| computed via bump-and-revalue on the MC pricer

The research question: "Does XAI recover financial sensitivities?"

We answer it with three complementary statistics:

1. Spearman rank correlation between SHAP importance and |Greek| vectors.
   Computed both globally (over all 12 features) and per-sample (then
   averaged).

2. Match rate: fraction of samples where SHAP's top-ranked feature ==
   Greek's top-ranked feature (by |Greek|).

3. Sign agreement: for features where sign of Greek is unambiguous and
   consistent across the test set, check that SHAP attribution sign agrees.
   Relevant for: delta (should be +), vega (should be −), cega (should be +),
   div_sens (should be −).

Feature ordering (12-dim, canonical throughout):
  [spot1, spot2, spot3, vol1, vol2, vol3, rho, rate, div1, div2, div3, ttm]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.pricer.greeks import GREEK_NAMES, FEATURE_NAMES, BumpAndRevalue, Greeks


# Features whose Greek sign is unambiguously positive / negative at ATM
_EXPECTED_POSITIVE_GREEK_IDX = [0, 1, 2, 6]   # delta1..3, cega
_EXPECTED_NEGATIVE_GREEK_IDX = [3, 4, 5, 8, 9, 10]  # vega1..3, div1..3


def compute_greeks_batch(
    X_samples: np.ndarray,
    bnr: BumpAndRevalue,
    seed_offset: int = 0,
) -> np.ndarray:
    """
    Compute Greeks for each row of X_samples.

    Returns
    -------
    G : np.ndarray, shape (n_samples, 12)
        Raw (signed) Greek values in canonical feature order.
    """
    n = len(X_samples)
    G = np.empty((n, 12), dtype=np.float64)

    for i, row in enumerate(X_samples):
        from src.data.sampler import unpack_row
        params = unpack_row(row)
        g = bnr.compute(
            params["spots"], params["vols"], params["rho"],
            params["rate"], params["div_yields"], params["T"],
        )
        G[i] = g.as_array

    return G


def global_spearman(
    shap_importance: np.ndarray,   # (12,) mean |SHAP|
    greek_magnitudes: np.ndarray,  # (12,) mean |Greek|
) -> float:
    """Spearman ρ between global SHAP importance and global |Greek| ranking."""
    corr, _ = spearmanr(shap_importance, greek_magnitudes)
    return float(corr)


def per_sample_spearman(
    shap_values: np.ndarray,   # (n, 12)
    greeks:      np.ndarray,   # (n, 12)
) -> np.ndarray:
    """
    Compute Spearman correlation between |SHAP| and |Greek| row-by-row.

    Returns array of shape (n,).  Rows where |Greek| has zero variance
    (degenerate case) are assigned NaN.
    """
    n = len(shap_values)
    corrs = np.empty(n)
    for i in range(n):
        abs_shap = np.abs(shap_values[i])
        abs_g    = np.abs(greeks[i])
        if abs_g.std() < 1e-10:
            corrs[i] = np.nan
        else:
            r, _ = spearmanr(abs_shap, abs_g)
            corrs[i] = r
    return corrs


def top_feature_match_rate(
    shap_values: np.ndarray,   # (n, 12)
    greeks:      np.ndarray,   # (n, 12)
) -> float:
    """
    Fraction of samples where argmax(|SHAP|) == argmax(|Greek|).
    """
    top_shap  = np.argmax(np.abs(shap_values), axis=1)
    top_greek = np.argmax(np.abs(greeks),       axis=1)
    return float((top_shap == top_greek).mean())


def sign_agreement(
    shap_values: np.ndarray,   # (n, 12)
    greeks:      np.ndarray,   # (n, 12)
    feature_idx: list[int] | None = None,
) -> dict[str, float]:
    """
    For each feature (or subset), compute the fraction of samples where
    sign(SHAP) == sign(Greek).  Returns dict keyed by feature name.
    """
    if feature_idx is None:
        feature_idx = list(range(shap_values.shape[1]))

    result = {}
    for i in feature_idx:
        # Only count samples where the Greek is non-negligible (avoid noise)
        sig_mask = np.abs(greeks[:, i]) > 1e-6
        if sig_mask.sum() == 0:
            result[FEATURE_NAMES[i]] = float("nan")
            continue
        same_sign = np.sign(shap_values[sig_mask, i]) == np.sign(greeks[sig_mask, i])
        result[FEATURE_NAMES[i]] = float(same_sign.mean())

    return result


def run_validation(
    shap_values: np.ndarray,   # (n_explain, 12)
    X_explain:   np.ndarray,   # (n_explain, 12)
    greeks:      np.ndarray,   # (n_explain, 12)
) -> dict:
    """
    Run the full validation suite and return a results dict.

    Results dict keys:
        global_spearman           – scalar correlation between global rankings
        per_sample_spearman_mean  – mean per-sample Spearman corr
        per_sample_spearman_median
        top_feature_match_rate    – % top-feature agreement
        sign_agreement            – per-feature sign agreement fractions
        global_shap_importance    – (12,) array
        global_greek_magnitude    – (12,) array
        feature_names, greek_names
    """
    global_shap = np.abs(shap_values).mean(axis=0)
    global_gk   = np.abs(greeks).mean(axis=0)

    gs = global_spearman(global_shap, global_gk)
    ps = per_sample_spearman(shap_values, greeks)
    mr = top_feature_match_rate(shap_values, greeks)
    sa = sign_agreement(
        shap_values, greeks,
        feature_idx=_EXPECTED_POSITIVE_GREEK_IDX + _EXPECTED_NEGATIVE_GREEK_IDX,
    )

    return {
        "global_spearman":            gs,
        "per_sample_spearman_mean":   float(np.nanmean(ps)),
        "per_sample_spearman_median": float(np.nanmedian(ps)),
        "top_feature_match_rate":     mr,
        "sign_agreement":             sa,
        "global_shap_importance":     global_shap.tolist(),
        "global_greek_magnitude":     global_gk.tolist(),
        "feature_names":              FEATURE_NAMES,
        "greek_names":                GREEK_NAMES,
    }


def save_validation_results(results: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Convert numpy arrays to lists for JSON serialisation
    serialisable = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in results.items()
    }
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"Validation results saved to {path}")
