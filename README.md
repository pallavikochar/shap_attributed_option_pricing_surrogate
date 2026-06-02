# SHAP-Attributed Option Pricing Surrogate

**Research question:** *Does explainable AI recover the financial sensitivities (Greeks) we already know from first principles?*

We price a 2-year worst-of autocallable note with a neural network surrogate trained on Monte Carlo labels, then apply DeepSHAP to decompose which inputs drive the price. The headline result is a quantitative comparison of SHAP feature importances against bump-and-revalue Greeks computed directly from the MC pricer.

---

## Product: Worst-of Autocallable Note

| Parameter | Value |
|---|---|
| Underlyings | 3 assets (AAPL / AMZN / GOOGL, configurable) |
| Maturity | 2 years |
| Observation schedule | Quarterly (8 dates) |
| Autocall trigger | Worst-of performance ≥ 100% of initial spot |
| Coupon | Memory coupon: 8% p.a.; if autocall at quarter *k*, pays *k* × 2% of notional |
| Barrier | European, 50% of initial spot, observed at maturity only |
| Discounting | Continuous OIS rate |

**Memory coupon example:** If the note has not autocalled for 3 quarters but triggers at Q4, it pays 4 × 2% = 8% of notional in accumulated coupons plus return of principal — the investor receives all "missed" coupons.

---

## Methodology

### 1. Ground-truth pricer (MC engine)

- Correlated GBM via Cholesky decomposition of an **equicorrelation matrix** (single scalar ρ, always PSD)
- Date-exact simulation: paths jump directly between quarterly observation dates (exact for this product since the barrier is European and autocall is discrete)
- 10,000 paths per pricing call during dataset generation; 50,000 for Greek computation
- Common random numbers (CRN): identical seed for up/down bumps in Greek calculation to reduce variance
- Validated against: moment tests, correlation tests, KS log-normality test, and closed-form benchmark for the single-asset/single-observation degenerate case

### 2. Input space and sampling ranges

All ranges are documented here, not hardcoded silently.

| Feature | Symbol | Range | Distribution | Rationale |
|---|---|---|---|---|
| Moneyness (×3 assets) | Sᵢ/K | [0.70, 1.40] | Latin Hypercube | Covers deep-barrier (0.70 = 30% below strike) to strong autocall territory (1.40). ATM=1.0 is the centre. |
| Volatility (×3 assets) | σᵢ | [0.15, 0.60] | Latin Hypercube | 15% = low-vol blue chip; 60% = acute tech stress. Covers observed AAPL/AMZN/GOOGL implied-vol surface 2018–2024. |
| Equicorrelation | ρ | [0.10, 0.95] | Latin Hypercube | Single-parameter equicorrelation guarantees PSD. Avoids near-zero (unrealistic for same-sector) and near-1 (degenerate single-asset). |
| Risk-free rate | r | [0.02, 0.07] | Latin Hypercube | SOFR/OIS range in post-2022 rate environment. |
| Dividend yields (×3) | qᵢ | [0.00, 0.03] | Latin Hypercube | 0% = Amazon/Google style; 3% = mature dividend-payer upper bound. |
| Time to maturity | T | [0.25, 2.00] yrs | Latin Hypercube | Full product life down to one remaining quarterly observation. |

**Sampling method:** Latin Hypercube Sampling (scipy.stats.qmc) stratifies each marginal dimension, giving better coverage than pure random at the same sample count. This matters for a 12-dimensional input space.

### 3. Surrogate neural network

```
Input(12) → z-score norm → [Linear(256) → BN → GELU] × 2
          → [Linear(128) → BN → GELU] → [Linear(64) → BN → GELU]
          → Linear(1)
```

- Normalisation is baked into the model as a non-trainable buffer layer so SHAP receives raw, interpretable inputs
- Adam optimiser, CosineAnnealingLR, early stopping (patience = 20)
- MSE loss

### 4. SHAP attribution (DeepSHAP)

**Why DeepSHAP over KernelSHAP:**
- ~100–1000× faster on a differentiable PyTorch model
- No additional Monte Carlo noise (KernelSHAP re-evaluates the model on masked inputs)
- Exact additivity: `Σ SHAP_i = f(x) − E[f(X)]` by construction
- Works correctly through BatchNorm + GELU layers

Background reference set: 500 random samples from the training set.

### 5. Validation: SHAP vs. Greeks

| Metric | Description |
|---|---|
| Global Spearman ρ | Rank correlation between global SHAP importance and `|Greek|` vectors (12 features) |
| Per-sample Spearman | Row-by-row rank correlation, reported as distribution (median + mean) |
| Top-feature match rate | % of samples where `argmax(|SHAP|) == argmax(|Greek|)` |
| Sign agreement | For 9 features with unambiguous Greek sign, fraction where `sign(SHAP) == sign(Greek)` |

---

## Results

*(Populated after running the pipeline)*

### Surrogate accuracy

| Metric | Value |
|---|---|
| Median APE | — |
| 95th-percentile APE | — |
| RMSE | — |
| Speed-up vs. MC | — × |

### SHAP vs. Greeks validation

| Metric | Value |
|---|---|
| Global Spearman ρ | — |
| Per-sample Spearman (median) | — |
| Top-feature match rate | — |

### Key plot

`data/plots/shap_vs_greeks.png` — SHAP global importance vs. |Greek| per feature (both normalised). Ideal: bars aligned, high Spearman ρ.

---

## Repo structure

```
src/
  pricer/    mc_engine.py  payoff.py  greeks.py
  data/      sampler.py    dataset.py
  model/     network.py    train.py
  explain/   shap_layer.py
  validate/  comparison.py plots.py
app/
  api/       main.py  schemas.py          (FastAPI — imports src/ directly)
  web/       src/App.jsx  components/...   (React + Vite)
tests/
  test_mc_engine.py  test_payoff.py  test_greeks.py
notebooks/  demo.ipynb
config.yaml
run_all.py
requirements.txt
```

---

## Quickstart

### Quant pipeline

```bash
pip install -r requirements.txt

# Full pipeline: data → train → greeks → shap → validate → plots
python run_all.py

# Individual stages
python run_all.py --stage data      # ~5-15 min (50k × 10k MC paths)
python run_all.py --stage train     # ~5-10 min
python run_all.py --stage greeks    # ~30-90 min (300 pts × 50k paths × 20 bump calls)
python run_all.py --stage shap      # ~2-5 min (DeepSHAP)
python run_all.py --stage validate  # seconds (plots + Spearman stats)

# Unit tests (32 tests, < 5 seconds)
pytest tests/ -v
```

### Interactive frontend

The FastAPI + React app lets you move sliders and see surrogate vs. MC prices
side-by-side, with live SHAP waterfall charts.

**Prerequisites:** run the quant pipeline first so the model checkpoint exists.

```bash
# Terminal 1 — API server (port 8000)
uvicorn app.api.main:app --reload --port 8000

# Terminal 2 — React dev server (port 5173)
cd app/web
npm install
npm run dev
# → open http://localhost:5173
```

**What you'll see:**
- Neural-network price in < 1 ms, updating live as sliders move
- "Run MC" button triggers MC ground-truth pricing (0.5–5 s with 5k paths)
- Speed-up factor displayed automatically once both prices are available
- SHAP waterfall chart updates on every slider change showing which inputs drive the current price
- Research context note linking to the validation plots

**API endpoints** (FastAPI docs at `http://localhost:8000/docs`):

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Readiness probe; reports model-loaded status |
| `POST` | `/price` | Surrogate inference (< 1 ms) |
| `POST` | `/price/mc` | MC ground truth (`?n_paths=5000`) |
| `POST` | `/explain` | DeepSHAP attributions, sorted by `\|SHAP\|` |

---

## Documented limitations

### 1. Surrogate extrapolation
The NN is trained on inputs uniformly distributed over the specified ranges. Pricing outside those ranges (e.g., moneyness < 0.7 or vol > 0.6) involves extrapolation that the network is not designed for. Stress slices at the boundary of the training region (`data/plots/accuracy_scatter_stress*.png`) quantify this degradation.

### 2. SHAP additivity vs. interaction effects
DeepSHAP decomposes the prediction into additive per-feature contributions. The actual pricing function contains interaction effects (e.g., the joint effect of high vol AND low spot is more than the sum of each). SHAP attributes these interactions by averaging over the background distribution, which means individual SHAP values depend on the choice of background set.

### 3. MC noise floor on Greeks
Bump-and-revalue Greeks are estimated by finite differences of noisy MC prices. With 50,000 paths and 1% bumps, the standard error on each Greek estimate is approximately:
`SE_Greek ≈ 2 × SE_price / (2 × bump_size)` = `2 × σ/√N / (2 × 0.01)`.
For σ ≈ 0.05 (typical payoff std): `SE_Greek ≈ 0.05 / (0.01 × 224) ≈ 0.022`.
Central differences with CRN reduce this by roughly √2. Greeks with magnitude < ~0.05 should be treated with caution.

### 4. Equicorrelation approximation
The product uses a single equicorrelation parameter ρ rather than 3 independent pairwise correlations. This reduces the input dimension by 2 and ensures PSD matrices but removes the ability to express differential correlation regimes (e.g., AAPL–AMZN high, AMZN–GOOGL low). A full 3-parameter correlation surface would require rejection sampling or a Cholesky parameterisation.

### 5. Static product terms
Coupon rate (8% p.a.), autocall level (100%), and barrier (50%) are fixed product parameters, not model inputs. In practice these vary across ISIN — they could be added as inputs, but would expand the input dimension and require a larger training set.

### 6. No path history
The surrogate is trained on "fresh start" inputs (current moneyness + TTM). A note mid-life that has narrowly missed autocall at several preceding observations would carry different risk characteristics than the model captures. The surrogate does not ingest path history or the number of previous near-misses.
