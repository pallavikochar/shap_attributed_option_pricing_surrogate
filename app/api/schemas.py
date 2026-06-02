"""Pydantic request/response models for the derivatives pricing API."""

from __future__ import annotations

from typing import Annotated, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator


# ── Existing autocallable schemas (unchanged) ─────────────────────────────────

class NoteInputs(BaseModel):
    """Variable-N-asset input for the worst-of autocallable note."""
    spots:      list[Annotated[float, Field(ge=0.50, le=1.50)]]
    vols:       list[Annotated[float, Field(ge=0.05, le=0.80)]]
    rho:        float = Field(0.50, ge=0.01, le=0.99)
    rate:       float = Field(0.05, ge=0.00, le=0.15)
    div_yields: list[Annotated[float, Field(ge=0.00, le=0.05)]]
    ttm:        float = Field(1.00, ge=0.25, le=2.00)

    @model_validator(mode='after')
    def consistent_lengths(self) -> 'NoteInputs':
        n = len(self.spots)
        if n < 1:
            raise ValueError("At least 1 asset required")
        if len(self.vols) != n or len(self.div_yields) != n:
            raise ValueError("spots, vols, div_yields must all have the same length")
        return self

    @property
    def n_assets(self) -> int:
        return len(self.spots)

    def to_array(self) -> np.ndarray:
        return np.array(
            [*self.spots, *self.vols, self.rho, self.rate, *self.div_yields, self.ttm],
            dtype=np.float32,
        )


class PriceResponse(BaseModel):
    surrogate_price: float
    surrogate_latency_ms: float


class MCPriceResponse(BaseModel):
    mc_price: float
    mc_std_error: float
    mc_latency_ms: float
    n_paths: int
    n_assets: int


class SHAPEntry(BaseModel):
    feature: str
    value: float
    shap: float


class ExplainResponse(BaseModel):
    attributions: list[SHAPEntry]
    expected_value: float
    predicted_price: float


# ── General multi-product pricing schemas ─────────────────────────────────────

class AssetInput(BaseModel):
    spot:  float = Field(1.00, gt=0.0,  description="Current spot (or moneyness S/K₀)")
    vol:   float = Field(0.25, gt=0.0,  description="Annual log-volatility")
    div:   float = Field(0.01, ge=0.0,  description="Continuous dividend yield")


class MarketParams(BaseModel):
    rho:  float = Field(0.50, ge=-0.99, le=0.99, description="Equicorrelation (or pairwise ρ for 2-asset)")
    rate: float = Field(0.05, ge=0.00,  le=0.20,  description="Domestic risk-free (OIS) rate")
    ttm:  float = Field(1.00, gt=0.00,  le=10.0,  description="Time to maturity in years")


class OISCurve(BaseModel):
    """Optional OIS curve for 4-date BSM convention (FIN513 §3)."""
    t1: float = Field(0.0,  description="T1 settlement (years from T0)")
    t2: float = Field(1.0,  description="T2 valuation (years from T0)")
    t3: float = Field(1.0,  description="T3 maturity / pay date (years from T0)")
    r_t2: float = Field(0.05, description="r(0,T2) — spot rate to valuation")
    r_t1: float = Field(0.00, description="r(0,T1) — spot rate to settlement")
    r_t3: float = Field(0.05, description="r(0,T3) — spot rate to maturity")
    use_4date: bool = Field(False, description="Enable 4-date convention")


class ProductConfig(BaseModel):
    """Product-specific configuration. All fields optional — use only what the product needs."""
    option_type:    str   = Field("call",  description="'call' or 'put'")
    exercise:       str   = Field("european", description="'european' or 'american'")
    strike:         float = Field(1.00, gt=0.0,  description="Strike K (relative to spot)")
    barrier:        float = Field(0.70, gt=0.0,  description="Barrier B (relative to spot)")
    barrier_type:   str   = Field("down-in",     description="'down-in','down-out','up-in','up-out'")
    digital_amount: float = Field(1.00, gt=0.0,  description="Payout A for digital options")
    r_foreign:      float = Field(0.03, ge=0.00, description="Foreign rate rP (FX/quanto)")
    quanto_fx_vol:  float = Field(0.15, gt=0.0,  description="FX vol σe (quanto)")
    quanto_rho:     float = Field(0.30, ge=-0.99, le=0.99, description="ρ(S,e) for quanto")
    coupon:         float = Field(0.035, ge=0.0, description="Per-observation coupon (callable note)")
    n_obs:          int   = Field(8,    ge=1,    description="Number of observation dates")
    n_avg_dates:    int   = Field(5,    ge=1,    description="Final averaging dates (trigger jump / Asian)")
    upside_pct:     float = Field(0.1145, ge=0.0, description="Fixed upside payment fraction (trigger jump)")
    # 4-date OIS fields
    ois: OISCurve = Field(default_factory=OISCurve)
    # Binomial
    n_steps:         int = Field(200, ge=10, le=2000, description="Binomial steps N")
    binomial_method: str = Field("CRR", description="'CRR' | 'LR' | 'JR' | 'Tian'")


class GeneralPricingRequest(BaseModel):
    """
    Unified request for analytical / MC / binomial pricing of any product.
    product_type values:
      vanilla_call, vanilla_put
      digital_call, digital_put
      barrier_down_in_call, barrier_down_out_call,
      barrier_up_in_call, barrier_up_out_call,
      barrier_down_in_put, barrier_down_out_put
      exchange_option
      geometric_avg_call, geometric_avg_put
      fx_call, fx_put
      quanto_call, quanto_put
      asian_avg_call, asian_avg_put
      callable_yield_note
      worst_of_autocall  (uses /price + /price/mc + /explain)
    """
    product_type: str
    assets:  list[AssetInput]
    market:  MarketParams
    config:  ProductConfig = Field(default_factory=ProductConfig)

    @model_validator(mode='after')
    def at_least_one_asset(self) -> 'GeneralPricingRequest':
        if len(self.assets) < 1:
            raise ValueError("At least one asset required")
        return self


class GreeksResult(BaseModel):
    delta:  Optional[float] = None
    gamma:  Optional[float] = None
    vega:   Optional[float] = None
    theta:  Optional[float] = None
    rho:    Optional[float] = None
    extras: dict = Field(default_factory=dict)


class AnalyticsResponse(BaseModel):
    price:        float
    method:       str
    formula_note: str  = ""
    greeks:       dict = Field(default_factory=dict)
    latency_ms:   float = 0.0


class GeneralMCResponse(BaseModel):
    mc_price:       float
    mc_std_error:   float
    mc_latency_ms:  float
    n_paths:        int
    product_type:   str


class BinomialResponse(BaseModel):
    price:        float
    method:       str
    n_steps:      int
    formula_note: str  = ""
    latency_ms:   float = 0.0


# ── Structured product schemas ─────────────────────────────────────────────────

class DualDirectionalRequest(BaseModel):
    """
    Inputs for a Dual Directional Buffered Participation Security (JPMorgan-style).
    All levels are expressed as fractions of S₀ (e.g. buffer=0.10 means 10%).
    """
    buffer:          float          = Field(0.10,    gt=0.0,  lt=0.50)
    cap:             float          = Field(1.1225,  gt=1.0,  lt=2.0)
    min_payment:     float          = Field(0.10,    ge=0.0,  lt=0.50)
    participation:   float          = Field(1.00,    gt=0.0,  le=2.0)
    notional:        float          = Field(1000.0,  gt=0.0)
    issue_price:     float          = Field(1000.0,  gt=0.0)
    issuer_estimate: float          = Field(970.40,  gt=0.0)
    rate:            float          = Field(0.043,   ge=0.0,  le=0.20)
    div_yield:       float          = Field(0.006,   ge=0.0,  le=0.15)
    ttm:             float          = Field(1.25,    gt=0.0,  le=10.0)
    vol:             float          = Field(0.18,    gt=0.0,  le=1.0)
    vol_at_buffer:   Optional[float] = None
    vol_at_atm:      Optional[float] = None
    vol_at_cap:      Optional[float] = None


class ComponentResult(BaseModel):
    label:          str
    position:       str
    quantity:       float
    kind:           str
    strike:         float
    vol:            float
    unit_price:     float
    notional_value: float


class StructuredProductResponse(BaseModel):
    fair_value:      float
    components:      list[ComponentResult]
    issue_price:     float
    issuer_estimate: float
    premium:         float
    payoff_xs:       list[float]
    payoff_note:     list[float]
    payoff_index:    list[float]
    sensitivity:     dict
    params:          dict
    latency_ms:      float = 0.0
