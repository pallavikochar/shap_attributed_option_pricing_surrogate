"""
Surrogate training, evaluation, and speed benchmarking.

Training loop:
  - Adam optimiser, CosineAnnealingLR schedule
  - MSE loss
  - Early stopping on validation loss (patience configurable)
  - Checkpoint saved at best validation loss

Evaluation metrics:
  - Median and 95th-percentile absolute percentage error (APE) on test set
  - Speed-up factor: surrogate batch inference vs. same-size MC pricing
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model.network import PricingNet


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    hidden_dims: list[int] | None = None,
    dropout: float = 0.0,
    lr: float = 1e-3,
    batch_size: int = 1024,
    epochs: int = 150,
    patience: int = 20,
    seed: int = 456,
    checkpoint_path: str | Path = "data/model_checkpoint.pt",
) -> tuple[PricingNet, dict[str, Any]]:
    """
    Train a PricingNet surrogate and return the best-checkpoint model.

    Returns
    -------
    model : PricingNet
        Best model (lowest validation loss).
    history : dict
        'train_loss', 'val_loss' lists per epoch, 'best_epoch', 'best_val_loss'.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Input normalisation from training data
    input_mean = X_train.mean(axis=0).astype(np.float32)
    input_std  = X_train.std(axis=0).astype(np.float32)
    input_std  = np.where(input_std == 0, 1.0, input_std)  # guard against const cols

    model = PricingNet(input_mean, input_std, hidden_dims=hidden_dims, dropout=dropout)

    # Tensors
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    Xv = torch.tensor(X_val,   dtype=torch.float32)
    yv = torch.tensor(y_val,   dtype=torch.float32).unsqueeze(1)

    train_loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size,
                              shuffle=True, drop_last=False)

    optimiser  = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=epochs, eta_min=lr * 0.01
    )
    criterion  = nn.MSELoss()

    history: dict[str, Any] = {
        "train_loss": [], "val_loss": [],
        "best_epoch": 0, "best_val_loss": float("inf"),
    }
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        train_losses = []
        for Xb, yb in train_loader:
            optimiser.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            train_losses.append(loss.item())
        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xv), yv).item()

        epoch_train_loss = float(np.mean(train_losses))
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < history["best_val_loss"]:
            history["best_val_loss"] = val_loss
            history["best_epoch"]    = epoch
            torch.save(model.state_dict(), checkpoint_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs}  "
                f"train_loss={epoch_train_loss:.6f}  "
                f"val_loss={val_loss:.6f}  "
                f"best={history['best_val_loss']:.6f} (ep {history['best_epoch']})"
            )

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    # Reload best weights
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.eval()
    return model, history


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(
    model: PricingNet,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """
    Compute accuracy metrics on the held-out test set.

    Returns
    -------
    dict with keys: median_ape, p95_ape, rmse, mae
        APE = absolute percentage error = |ŷ - y| / |y| × 100.
        Expressed in percent of notional.
    """
    y_pred = model.predict_numpy(X_test)
    ape = np.abs(y_pred - y_test) / np.abs(y_test) * 100.0

    return {
        "median_ape_pct": float(np.median(ape)),
        "p95_ape_pct":    float(np.percentile(ape, 95)),
        "rmse":           float(np.sqrt(np.mean((y_pred - y_test) ** 2))),
        "mae":            float(np.mean(np.abs(y_pred - y_test))),
        "n_test":         len(y_test),
    }


def benchmark_speedup(
    model: PricingNet,
    X_sample: np.ndarray,
    engine,
    payoff,
    n_paths_mc: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Measure inference latency for the surrogate vs. MC pricing for the same
    inputs, and return the speed-up ratio.

    The surrogate is benchmarked in batch mode (single forward pass for all
    rows in X_sample).  MC is benchmarked sequentially (one pricing call per
    row, as in dataset generation).

    Returns
    -------
    dict with: surrogate_ms_per_sample, mc_ms_per_sample, speedup_factor.
    """
    from src.data.sampler import unpack_row
    import numpy as np

    n = len(X_sample)
    K = np.ones(engine.n_assets, dtype=np.float64)

    # ── Surrogate timing ──────────────────────────────────────────────────
    model.eval()
    t0 = time.perf_counter()
    _ = model.predict_numpy(X_sample)
    surrogate_elapsed = time.perf_counter() - t0

    # ── MC timing (small subset to keep test reasonable) ─────────────────
    n_mc = min(n, 50)   # benchmark 50 samples to estimate per-sample cost
    t0 = time.perf_counter()
    for i in range(n_mc):
        params = unpack_row(X_sample[i])
        obs_times = payoff.make_obs_times(params["T"])
        engine.price(params["spots"], params["vols"], params["rho"],
                     params["rate"], params["div_yields"],
                     obs_times, payoff, n_paths=n_paths_mc, seed=seed, K=K)
    mc_elapsed = time.perf_counter() - t0
    mc_per_sample = mc_elapsed / n_mc

    surrogate_per_sample = surrogate_elapsed / n
    speedup = mc_per_sample / surrogate_per_sample

    return {
        "surrogate_ms_per_sample": surrogate_per_sample * 1000,
        "mc_ms_per_sample":        mc_per_sample * 1000,
        "speedup_factor":          speedup,
        "n_surrogate":             n,
        "n_mc_benchmark":          n_mc,
    }
