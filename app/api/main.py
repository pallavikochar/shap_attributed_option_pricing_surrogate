"""
FastAPI service for the SHAP autocallable surrogate.

Endpoints
---------
GET  /health        – readiness probe; reports whether model is loaded
POST /price         – surrogate inference (< 1 ms)
POST /price/mc      – MC ground-truth pricing (0.5 – 5 s depending on n_paths)
POST /explain       – DeepSHAP attributions for the given inputs

All pricing logic is imported directly from src/; nothing is reimplemented here.

Usage
-----
From the project root:
    uvicorn app.api.main:app --reload --port 8000

Or from inside app/api/:
    cd /path/to/project && uvicorn app.api.main:app --reload --port 8000
"""

from __future__ import annotations

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# ── Path setup: project root must be importable ───────────────────────────────
ROOT = Path(__file__).resolve().parents[2]   # /Project
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sampler import FEATURE_NAMES               # noqa: E402
from src.explain.shap_layer import compute_shap_values   # noqa: E402
from src.model.network import PricingNet                 # noqa: E402
from src.pricer.mc_engine import MCEngine                # noqa: E402
from src.pricer.payoff import WorstOfAutocall            # noqa: E402
from app.api.schemas import (                            # noqa: E402
    ExplainResponse, MCPriceResponse, NoteInputs, PriceResponse, SHAPEntry,
    GeneralPricingRequest, AnalyticsResponse, GeneralMCResponse, BinomialResponse,
    DualDirectionalRequest, StructuredProductResponse, ComponentResult,
)

# ── Module-level singletons (populated during lifespan) ──────────────────────
_model: PricingNet | None = None
_engine: MCEngine | None = None
_payoff: WorstOfAutocall | None = None
_X_background: np.ndarray | None = None
_cfg: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _engine, _payoff, _X_background, _cfg

    cfg_path = ROOT / "config.yaml"
    with open(cfg_path) as f:
        _cfg = yaml.safe_load(f)

    p = _cfg["product"]
    _engine = MCEngine(n_assets=p["n_assets"])
    _payoff = WorstOfAutocall(
        coupon_rate=p["coupon_rate"],
        autocall_level=p["autocall_level"],
        barrier=p["barrier"],
        coupon_freq=p["coupon_freq"],
    )

    ckpt_path    = ROOT / _cfg["model"]["checkpoint_path"]
    dataset_path = ROOT / _cfg["data"]["cache_path"]

    if ckpt_path.exists() and dataset_path.exists():
        data    = np.load(dataset_path, allow_pickle=True)
        X_train = data["X"][data["idx_train"]]

        mean = X_train.mean(axis=0).astype(np.float32)
        std  = X_train.std(axis=0).astype(np.float32)
        std  = np.where(std == 0, 1.0, std)

        _model = PricingNet(mean, std, hidden_dims=_cfg["model"]["hidden_dims"])
        _model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        _model.eval()

        rng           = np.random.default_rng(42)
        bg_idx        = rng.choice(len(X_train), size=min(500, len(X_train)), replace=False)
        _X_background = X_train[bg_idx].astype(np.float32)
        print(f"[startup] surrogate loaded from {ckpt_path}")
    else:
        print(
            "[startup] WARNING: model or dataset not found — "
            "run `python run_all.py --stage data` then `--stage train` first. "
            "/price and /explain will return errors until the model is loaded."
        )

    yield   # serve requests


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Derivatives Pricing Suite",
    description=(
        "Multi-product derivatives pricer: closed-form analytics, Monte Carlo, "
        "CRR binomial, and neural-network surrogate with DeepSHAP attribution."
    ),
    version="2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "background_size": len(_X_background) if _X_background is not None else 0,
    }


@app.post("/price", response_model=PriceResponse)
def price_surrogate(inp: NoteInputs) -> PriceResponse:
    """Surrogate inference — typically < 1 ms. Requires exactly 3 assets."""
    if _model is None:
        raise HTTPException(503, "model_not_loaded")
    if inp.n_assets != 3:
        raise HTTPException(422, f"Surrogate trained on 3 assets; got {inp.n_assets}")

    x = inp.to_array().reshape(1, -1)
    t0    = time.perf_counter()
    price = float(_model.predict_numpy(x)[0])
    ms    = (time.perf_counter() - t0) * 1000

    return PriceResponse(surrogate_price=price, surrogate_latency_ms=ms)


@app.post("/price/mc", response_model=MCPriceResponse)
def price_mc(inp: NoteInputs, n_paths: int = 5_000) -> MCPriceResponse:
    """MC ground-truth pricing. Works for any number of assets (N ≥ 1)."""
    from src.pricer.mc_engine import MCEngine as _MCEngineLocal
    engine = _MCEngineLocal(n_assets=inp.n_assets)

    spots      = np.array(inp.spots,      dtype=np.float64)
    vols       = np.array(inp.vols,       dtype=np.float64)
    div_yields = np.array(inp.div_yields, dtype=np.float64)
    K          = np.ones(inp.n_assets,    dtype=np.float64)
    obs_times  = _payoff.make_obs_times(inp.ttm)

    t0     = time.perf_counter()
    result = engine.price(
        spots, vols, inp.rho, inp.rate, div_yields,
        obs_times, _payoff,
        n_paths=n_paths, seed=42, K=K,
    )
    ms = (time.perf_counter() - t0) * 1000

    return MCPriceResponse(
        mc_price=result.price,
        mc_std_error=result.std_error,
        mc_latency_ms=ms,
        n_paths=n_paths,
        n_assets=inp.n_assets,
    )


# ── General Analytical Pricing ────────────────────────────────────────────────

@app.post("/price/analytical", response_model=AnalyticsResponse)
def price_analytical(req: GeneralPricingRequest) -> AnalyticsResponse:
    """Closed-form pricing: BSM, BSM 4-date, Digital, Margrabe, GK, Geometric Avg."""
    from src.pricer.analytics import (
        bsm, bsm_4date, digital, margrabe, garman_kohlhagen, geometric_average_call,
    )

    pt   = req.product_type
    cfg  = req.config
    mkt  = req.market
    a    = req.assets
    t0   = time.perf_counter()

    def _r() -> float: return mkt.rate
    def _T() -> float: return mkt.ttm
    def _s0() -> float: return a[0].spot
    def _v0() -> float: return a[0].vol
    def _d0() -> float: return a[0].div

    if pt in ("vanilla_call", "vanilla_put"):
        otype = "call" if pt == "vanilla_call" else "put"
        if cfg.ois.use_4date:
            ois = cfg.ois
            res = bsm_4date(
                _s0(), cfg.strike, ois.r_t2, ois.r_t1, ois.r_t3,
                _d0(), _v0(), ois.t2, ois.t1, ois.t3, otype,
            )
        else:
            res = bsm(_s0(), cfg.strike, _r(), _d0(), _v0(), _T(), otype)

    elif pt in ("digital_call", "digital_put"):
        otype = "call" if pt == "digital_call" else "put"
        res = digital(_s0(), cfg.strike, _r(), _d0(), _v0(), _T(), otype, cfg.digital_amount)

    elif pt == "exchange_option":
        if len(a) < 2:
            raise HTTPException(422, "exchange_option requires 2 assets")
        res = margrabe(a[0].spot, a[1].spot, a[0].vol, a[1].vol,
                       mkt.rho, _T(), a[0].div, a[1].div)

    elif pt in ("geometric_avg_call", "geometric_avg_put"):
        if len(a) < 2:
            raise HTTPException(422, "geometric_avg requires 2 assets")
        res = geometric_average_call(
            a[0].spot, a[1].spot, cfg.strike,
            a[0].vol, a[1].vol, mkt.rho,
            _r(), _T(), a[0].div, a[1].div,
        )
        if pt == "geometric_avg_put":
            # put-call parity for geometric avg
            put_price = res.price + cfg.strike * np.exp(-_r() * _T()) - np.sqrt(a[0].spot * a[1].spot) * np.exp(-((a[0].div + a[1].div) / 2) * _T())
            res.price = float(max(put_price, 0.0))
            res.method = "Geometric Average Put (PCP)"

    elif pt in ("fx_call", "fx_put"):
        otype = "call" if pt == "fx_call" else "put"
        res = garman_kohlhagen(_s0(), cfg.strike, _r(), cfg.r_foreign, _v0(), _T(), otype)

    elif pt in ("quanto_call", "quanto_put"):
        otype = "call" if pt == "quanto_call" else "put"
        # Quanto: adjust drift by -ρ·σ·σe, then price as BSM
        quanto_adj_r = _r() - cfg.quanto_rho * _v0() * cfg.quanto_fx_vol
        res = bsm(_s0(), cfg.strike, quanto_adj_r, cfg.r_foreign, _v0(), _T(), otype)
        res.method = "Quanto BSM (drift-adjusted)"
        res.formula_note = f"μ_Q = rY − d − ρ·σ·σe = {quanto_adj_r:.4f}"

    else:
        raise HTTPException(422, f"No closed-form for product_type='{pt}'. Use /price/mc or /price/binomial.")

    ms = (time.perf_counter() - t0) * 1000
    return AnalyticsResponse(
        price=res.price,
        method=res.method,
        formula_note=res.formula_note,
        greeks=res.greeks,
        latency_ms=ms,
    )


# ── General MC Pricing ────────────────────────────────────────────────────────

@app.post("/price/mc/general", response_model=GeneralMCResponse)
def price_mc_general(req: GeneralPricingRequest, n_paths: int = 5_000) -> GeneralMCResponse:
    """Monte Carlo pricing for any supported product type."""
    import src.pricer.general_payoffs as gp
    from src.pricer.mc_engine import MCEngine as _MCLocal

    pt     = req.product_type
    cfg    = req.config
    mkt    = req.market
    assets = req.assets
    n_ast  = len(assets)

    spots      = np.array([a.spot for a in assets], dtype=np.float64)
    vols       = np.array([a.vol  for a in assets], dtype=np.float64)
    div_yields = np.array([a.div  for a in assets], dtype=np.float64)
    K_strike   = cfg.strike
    B          = cfg.barrier

    n_obs     = cfg.n_obs
    if pt == "trigger_jump_worst_of":
        # Build obs_times: monthly steps + dense final averaging window
        n_avg   = cfg.n_avg_dates
        n_pre   = max(1, n_obs - n_avg)
        t_pre   = np.linspace(mkt.ttm / n_obs, mkt.ttm * (1 - 5 / 365.25), n_pre)
        t_avg   = np.linspace(mkt.ttm * (1 - 5 / 365.25), mkt.ttm, n_avg + 1)[1:]
        obs_times = np.concatenate([t_pre, t_avg])
    else:
        obs_times = np.linspace(mkt.ttm / n_obs, mkt.ttm, n_obs)

    # Quanto: drift adjustment
    sim_rate = mkt.rate
    if pt in ("quanto_call", "quanto_put"):
        sim_rate = mkt.rate - cfg.quanto_rho * vols[0] * cfg.quanto_fx_vol

    engine = _MCLocal(n_assets=n_ast)

    # engine.price calls payoff_fn(paths, K_vec, rate)
    def _payoff_fn(paths: np.ndarray, _K: np.ndarray, _rate: float) -> np.ndarray:
        if pt == "vanilla_call":          return gp.vanilla_call(paths, K_strike)
        if pt == "vanilla_put":           return gp.vanilla_put(paths, K_strike)
        if pt == "digital_call":          return gp.digital_call(paths, K_strike, cfg.digital_amount)
        if pt == "digital_put":           return gp.digital_put(paths, K_strike, cfg.digital_amount)
        if pt == "barrier_down_in_call":  return gp.barrier_down_in_call(paths, K_strike, B)
        if pt == "barrier_down_out_call": return gp.barrier_down_out_call(paths, K_strike, B)
        if pt == "barrier_up_in_call":    return gp.barrier_up_in_call(paths, K_strike, B)
        if pt == "barrier_up_out_call":   return gp.barrier_up_out_call(paths, K_strike, B)
        if pt == "barrier_down_in_put":   return gp.barrier_down_in_put(paths, K_strike, B)
        if pt == "barrier_down_out_put":  return gp.barrier_down_out_put(paths, K_strike, B)
        if pt == "exchange_option":       return gp.exchange_option(paths)
        if pt in ("geometric_avg_call", "quanto_call", "fx_call"):
            return gp.vanilla_call(paths, K_strike)
        if pt in ("geometric_avg_put", "quanto_put", "fx_put"):
            return gp.vanilla_put(paths, K_strike)
        if pt == "asian_avg_call":        return gp.asian_avg_call(paths, K_strike)
        if pt == "asian_avg_put":         return gp.asian_avg_put(paths, K_strike)
        if pt == "callable_yield_note":
            return gp.callable_yield_note(paths, K_strike, cfg.coupon, mkt.rate, obs_times)
        if pt == "trigger_jump_worst_of":
            return gp.trigger_jump_worst_of(paths, cfg.barrier, cfg.upside_pct, cfg.n_avg_dates)
        if pt == "worst_of_autocall":
            from src.pricer.payoff import WorstOfAutocall
            coupon_freq = mkt.ttm / n_obs
            woa = WorstOfAutocall(
                coupon_rate=cfg.coupon,
                autocall_level=1.0,
                barrier=B,
                coupon_freq=coupon_freq,
            )
            return woa(paths, _K, _rate)
        raise ValueError(f"Unknown product_type='{pt}'")

    # Products that self-discount their cashflows (don't apply external discount)
    SELF_DISCOUNTING = {"callable_yield_note", "worst_of_autocall"}

    t0 = time.perf_counter()
    result = engine.price(
        spots, vols, mkt.rho, sim_rate, div_yields,
        obs_times, _payoff_fn,
        n_paths=n_paths, seed=42,
    )
    ms = (time.perf_counter() - t0) * 1000

    # Apply risk-free discount for products that return undiscounted payoffs
    disc = 1.0 if pt in SELF_DISCOUNTING else np.exp(-mkt.rate * mkt.ttm)
    mc_price = result.price * disc
    mc_se    = result.std_error * disc

    return GeneralMCResponse(
        mc_price=mc_price,
        mc_std_error=mc_se,
        mc_latency_ms=ms,
        n_paths=n_paths,
        product_type=pt,
    )


# ── CRR Binomial Pricing ──────────────────────────────────────────────────────

@app.post("/price/binomial", response_model=BinomialResponse)
def price_binomial(req: GeneralPricingRequest) -> BinomialResponse:
    """Binomial tree pricing (CRR / LR / JR / Tian) for European/American vanilla and digital options."""
    from src.pricer.binomial import binomial_tree

    pt  = req.product_type
    cfg = req.config
    mkt = req.market
    a   = req.assets[0]

    if pt not in ("vanilla_call", "vanilla_put", "digital_call", "digital_put"):
        raise HTTPException(
            422,
            f"Binomial pricer supports vanilla/digital call/put only; got '{pt}'. "
            "Use /price/mc/general for path-dependent products."
        )

    otype       = "call" if "call" in pt else "put"
    payoff_type = "digital" if "digital" in pt else "vanilla"

    from src.pricer.binomial import binomial_tree

    t0  = time.perf_counter()
    res = binomial_tree(
        S=a.spot, K=cfg.strike, r=mkt.rate, d=a.div,
        sigma=a.vol, T=mkt.ttm,
        option_type=otype,
        exercise=cfg.exercise,
        N=cfg.n_steps,
        payoff_type=payoff_type,
        A=cfg.digital_amount,
        tree_method=cfg.binomial_method,
    )
    ms = (time.perf_counter() - t0) * 1000

    return BinomialResponse(
        price=res.price,
        method=res.method,
        n_steps=res.n_steps,
        formula_note=res.formula_note,
        latency_ms=ms,
    )


# ── Structured product pricing ───────────────────────────────────────────────

@app.post("/price/structured/dual_directional", response_model=StructuredProductResponse)
def price_dual_directional(req: DualDirectionalRequest) -> StructuredProductResponse:
    """
    Static replication of a Dual Directional Buffered Participation Security.
    Decomposes the piecewise-linear payoff into: ZCB + Forward + Digital Call
    − 2×Call(K=B) + 2×Call(K=1) − participation×Call(K=C).
    """
    from src.pricer.structured import price_dual_directional_buffered

    t0  = time.perf_counter()
    res = price_dual_directional_buffered(
        r=req.rate,
        q=req.div_yield,
        vol=req.vol,
        T=req.ttm,
        buffer=req.buffer,
        cap=req.cap,
        min_payment=req.min_payment,
        participation=req.participation,
        notional=req.notional,
        issue_price=req.issue_price,
        issuer_estimate=req.issuer_estimate,
        vol_at_buffer=req.vol_at_buffer,
        vol_at_atm=req.vol_at_atm,
        vol_at_cap=req.vol_at_cap,
    )
    ms = (time.perf_counter() - t0) * 1000

    components = [
        ComponentResult(
            label=c.label,
            position=c.position,
            quantity=c.quantity,
            kind=c.kind,
            strike=c.strike,
            vol=c.vol,
            unit_price=c.unit_price,
            notional_value=c.value,
        )
        for c in res.components
    ]

    return StructuredProductResponse(
        fair_value=res.fair_value,
        components=components,
        issue_price=res.issue_price,
        issuer_estimate=res.issuer_estimate,
        premium=res.premium,
        payoff_xs=res.payoff_xs,
        payoff_note=res.payoff_note,
        payoff_index=res.payoff_index,
        sensitivity=res.sensitivity,
        params=res.params,
        latency_ms=ms,
    )


# ── Worst-of autocall (legacy surrogate + SHAP) ───────────────────────────────

@app.post("/explain", response_model=ExplainResponse)
def explain(inp: NoteInputs) -> ExplainResponse:
    """DeepSHAP attributions. Requires exactly 3 assets (surrogate constraint)."""
    if _model is None or _X_background is None:
        raise HTTPException(503, "model_not_loaded")
    if inp.n_assets != 3:
        raise HTTPException(422, f"SHAP requires 3-asset configuration; got {inp.n_assets}")

    x         = inp.to_array().reshape(1, -1).astype(np.float32)
    shap_vals = compute_shap_values(_model, _X_background, x)
    shap_row  = shap_vals[0]

    raw_vals = inp.to_array()
    order    = np.argsort(np.abs(shap_row))[::-1]

    attributions = [
        SHAPEntry(
            feature=FEATURE_NAMES[i],
            value=float(raw_vals[i]),
            shap=float(shap_row[i]),
        )
        for i in order
    ]

    predicted_price = float(_model.predict_numpy(x)[0])
    expected_value  = float(_model.predict_numpy(_X_background).mean())

    return ExplainResponse(
        attributions=attributions,
        expected_value=expected_value,
        predicted_price=predicted_price,
    )
