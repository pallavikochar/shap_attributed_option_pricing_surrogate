/**
 * API client for the Derivatives Pricing Suite.
 * All requests proxy through Vite /api → localhost:8000.
 */

const BASE = '/api'

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail ?? `HTTP ${res.status}`)
  }
  return res.json()
}

// ── Legacy worst-of autocall (NoteInputs format) ─────────────────────────────

export function buildLegacyPayload(assets, market) {
  return {
    spots:      assets.map(a => a.spot),
    vols:       assets.map(a => a.vol),
    rho:        market.rho,
    rate:       market.rate,
    div_yields: assets.map(a => a.div),
    ttm:        market.ttm,
  }
}

export function priceSurrogate(payload)         { return post('/price', payload) }
export function priceMCLegacy(payload, n = 5000) { return post(`/price/mc?n_paths=${n}`, payload) }
export function explain(payload)                 { return post('/explain', payload) }

// ── General pricing (GeneralPricingRequest format) ───────────────────────────

export function buildGeneralPayload(productType, assets, market, config) {
  return {
    product_type: productType,
    assets: assets.map(a => ({ spot: a.spot, vol: a.vol, div: a.div })),
    market: { rho: market.rho, rate: market.rate, ttm: market.ttm },
    config: {
      option_type:    config.option_type    ?? 'call',
      exercise:       config.exercise       ?? 'european',
      strike:         config.strike         ?? 1.0,
      barrier:        config.barrier        ?? 0.70,
      barrier_type:   config.barrier_type   ?? 'down-in',
      digital_amount: config.digital_amount ?? 1.0,
      r_foreign:      config.r_foreign      ?? 0.03,
      quanto_fx_vol:  config.quanto_fx_vol  ?? 0.15,
      quanto_rho:     config.quanto_rho     ?? 0.30,
      coupon:         config.coupon         ?? 0.035,
      n_obs:          config.n_obs          ?? 8,
      n_steps:         config.n_steps         ?? 200,
      binomial_method: config.binomial_method ?? 'CRR',
      n_avg_dates:     config.n_avg_dates     ?? 5,
      upside_pct:      config.upside_pct      ?? 0.1145,
      ois: {
        t1:       config.ois_t1   ?? 0.0,
        t2:       config.ois_t2   ?? market.ttm,
        t3:       config.ois_t3   ?? market.ttm,
        r_t1:     config.ois_r_t1 ?? 0.0,
        r_t2:     config.ois_r_t2 ?? market.rate,
        r_t3:     config.ois_r_t3 ?? market.rate,
        use_4date: config.use_4date ?? false,
      },
    },
  }
}

export function priceAnalytical(req)             { return post('/price/analytical', req) }
export function priceMCGeneral(req, n = 5000)    { return post(`/price/mc/general?n_paths=${n}`, req) }
export function priceBinomial(req)               { return post('/price/binomial', req) }
export function priceStructured(req)             { return post('/price/structured/dual_directional', req) }
