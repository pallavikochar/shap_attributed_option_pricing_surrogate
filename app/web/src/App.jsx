import React, { useCallback, useEffect, useState } from 'react'
import InputPanel from './components/InputPanel'
import ProductSelector from './components/ProductSelector'
import ProductConfig from './components/ProductConfig'
import StructuredConfig from './components/StructuredConfig'
import PricePanel from './components/PricePanel'
import GreeksPanel from './components/GreeksPanel'
import SHAPChart from './components/SHAPChart'
import PayoffDiagram from './components/PayoffDiagram'
import ComponentBreakdown from './components/ComponentBreakdown'
import {
  buildLegacyPayload, priceSurrogate, explain,
  buildGeneralPayload, priceAnalytical, priceMCGeneral, priceBinomial, priceMCLegacy,
  priceStructured,
} from './api'

// ── Constants ─────────────────────────────────────────────────────────────────

const DEFAULT_MARKET = { rho: 0.50, rate: 0.05, ttm: 1.00 }

const DEFAULT_CONFIG = {
  strike: 1.0, barrier: 0.70,
  digital_amount: 1.0,
  r_foreign: 0.03, quanto_fx_vol: 0.15, quanto_rho: 0.30,
  coupon: 0.035, n_obs: 8, n_steps: 200,
  binomial_method: 'CRR',
  exercise: 'european',
  use_4date: false,
  ois_t1: 0.0, ois_t2: 1.0, ois_t3: 1.0,
  ois_r_t1: 0.0, ois_r_t2: 0.05, ois_r_t3: 0.05,
  // Trigger jump / worst-of
  n_avg_dates: 5,
  upside_pct: 0.1145,
}

// JPMorgan NDX Dual Directional Buffered Note defaults (from term sheet)
const _today = new Date().toISOString().split('T')[0]
const _maturity = new Date(Date.now() + 1.25 * 365.25 * 86400_000).toISOString().split('T')[0]
const DEFAULT_STRUCTURED = {
  buffer: 0.10, cap: 1.1225, min_payment: 0.10, participation: 1.00,
  notional: 1000.0, issue_price: 1000.0, issuer_estimate: 970.40,
  rate: 0.043, div_yield: 0.006, ttm: 1.25, vol: 0.18,
  vol_at_buffer: null, vol_at_atm: null, vol_at_cap: null,
  use_dates: false,
  trade_date: _today,
  maturity_date: _maturity,
  extra_dates: [],   // [{label, date}] — user-defined T1, T2, … dates
}

const PRODUCT_METHODS = {
  vanilla_call:               ['analytical', 'binomial', 'mc'],
  vanilla_put:                ['analytical', 'binomial', 'mc'],
  digital_call:               ['analytical', 'binomial', 'mc'],
  digital_put:                ['analytical', 'binomial', 'mc'],
  exchange_option:            ['analytical', 'mc'],
  geometric_avg_call:         ['analytical', 'mc'],
  geometric_avg_put:          ['analytical', 'mc'],
  fx_call:                    ['analytical', 'mc'],
  fx_put:                     ['analytical', 'mc'],
  quanto_call:                ['analytical', 'mc'],
  quanto_put:                 ['analytical', 'mc'],
  barrier_down_in_call:       ['mc'],
  barrier_down_out_call:      ['mc'],
  barrier_up_in_call:         ['mc'],
  barrier_up_out_call:        ['mc'],
  barrier_down_in_put:        ['mc'],
  barrier_down_out_put:       ['mc'],
  asian_avg_call:             ['mc'],
  asian_avg_put:              ['mc'],
  callable_yield_note:        ['mc'],
  worst_of_autocall:          ['surrogate', 'mc'],
  dual_directional_buffered:  ['structured'],
  trigger_jump_worst_of:      ['mc'],
}

const METHOD_LABEL = {
  analytical: 'Analytical',
  binomial:   'Binomial',
  mc:         'Monte Carlo',
  surrogate:  'NN Surrogate',
  structured: 'Static Replication',
}

const AUTO_METHODS = new Set(['analytical', 'binomial', 'surrogate', 'structured'])

// ── Debounce hook ─────────────────────────────────────────────────────────────

function useDebounce(value, delay) {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), delay)
    return () => clearTimeout(t)
  }, [value, delay])
  return debounced
}

// ── App ───────────────────────────────────────────────────────────────────────

export default function App() {
  const [productType, setProductType] = useState('vanilla_call')
  const [method, setMethod]           = useState('analytical')
  const [assets, setAssets]           = useState([{ ticker: 'AAPL', spot: 1.0, vol: 0.25, div: 0.01 }])
  const [market, setMarket]           = useState(DEFAULT_MARKET)
  const [config, setConfig]           = useState(DEFAULT_CONFIG)

  const [structuredConfig, setStructuredConfig] = useState(DEFAULT_STRUCTURED)

  const [result,          setResult]  = useState(null)
  const [structuredResult, setStructuredResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error,   setError]   = useState(null)

  const [shapState, setShapState] = useState({
    attributions: null, expectedValue: null, predictedPrice: null, loading: false,
  })

  const dAssets          = useDebounce(assets, 350)
  const dMarket          = useDebounce(market, 350)
  const dConfig          = useDebounce(config, 350)
  const dStructuredConfig = useDebounce(structuredConfig, 400)

  // ── Product change resets method to first available ──────────────────────
  const handleProductChange = useCallback((pt) => {
    const methods = PRODUCT_METHODS[pt] ?? ['mc']
    setProductType(pt)
    setMethod(methods[0])
    setResult(null)
    setStructuredResult(null)
    setError(null)
    setShapState({ attributions: null, expectedValue: null, predictedPrice: null, loading: false })
  }, [])

  const handleStructuredChange = useCallback((key, val) => {
    setStructuredConfig(p => ({ ...p, [key]: val }))
  }, [])

  const handleMethodChange = useCallback((m) => {
    setMethod(m)
    setResult(null)
    setError(null)
  }, [])

  // ── Auto-price for analytical, binomial, surrogate, structured ──────────
  useEffect(() => {
    if (!AUTO_METHODS.has(method)) return
    let cancelled = false

    async function run() {
      setLoading(true)
      setError(null)
      try {
        if (method === 'structured') {
          let payload = { ...dStructuredConfig }
          if (payload.use_dates && payload.trade_date && payload.maturity_date) {
            const t0 = new Date(payload.trade_date)
            const tN = new Date(payload.maturity_date)
            payload.ttm = Math.max(0.01, (tN - t0) / (365.25 * 86400_000))
          }
          const res = await priceStructured(payload)
          if (cancelled) return
          setStructuredResult(res)
          setResult({ price: res.fair_value, latency_ms: res.latency_ms })
        } else if (method === 'surrogate') {
          if (dAssets.length !== 3) {
            setLoading(false)
            setError(`Surrogate requires exactly 3 assets (currently ${dAssets.length})`)
            return
          }
          const payload = buildLegacyPayload(dAssets, dMarket)
          setShapState(s => ({ ...s, loading: true }))
          const [priceRes, shapRes] = await Promise.all([
            priceSurrogate(payload),
            explain(payload),
          ])
          if (cancelled) return
          setResult({ price: priceRes.surrogate_price, latency_ms: priceRes.surrogate_latency_ms })
          setShapState({
            attributions: shapRes.attributions,
            expectedValue: shapRes.expected_value,
            predictedPrice: shapRes.predicted_price,
            loading: false,
          })
        } else {
          const req = buildGeneralPayload(productType, dAssets, dMarket, dConfig)
          const res = method === 'analytical'
            ? await priceAnalytical(req)
            : await priceBinomial(req)
          if (cancelled) return
          setResult(res)
        }
        setLoading(false)
      } catch (err) {
        if (cancelled) return
        setLoading(false)
        setError(err.message ?? 'API error')
        setShapState(s => ({ ...s, loading: false }))
      }
    }

    run()
    return () => { cancelled = true }
  }, [method, productType, dAssets, dMarket, dConfig, dStructuredConfig])

  // ── Manual MC ────────────────────────────────────────────────────────────
  const handleRunMC = useCallback(async () => {
    setLoading(true)
    setResult(null)
    setError(null)
    try {
      let res
      if (productType === 'worst_of_autocall') {
        const raw = await priceMCLegacy(buildLegacyPayload(assets, market), 5000)
        res = { mc_price: raw.mc_price, mc_std_error: raw.mc_std_error, mc_latency_ms: raw.mc_latency_ms, n_paths: raw.n_paths }
      } else {
        res = await priceMCGeneral(buildGeneralPayload(productType, assets, market, config), 5000)
      }
      setResult(res)
      setLoading(false)
    } catch (err) {
      setLoading(false)
      setError(err.message ?? 'MC error')
    }
  }, [productType, assets, market, config])

  // ── Asset / market / config mutations ────────────────────────────────────
  const handleAssetChange  = useCallback((i, field, val) => setAssets(p => p.map((a, j) => j === i ? { ...a, [field]: val } : a)), [])
  const handleAddAsset     = useCallback(() => setAssets(p => [...p, { ticker: '', spot: 1.0, vol: 0.25, div: 0.01 }]), [])
  const handleRemoveAsset  = useCallback((i) => setAssets(p => p.length > 1 ? p.filter((_, j) => j !== i) : p), [])
  const handleMarketChange = useCallback((key, val) => setMarket(p => ({ ...p, [key]: val })), [])
  const handleConfigChange = useCallback((key, val) => setConfig(p => ({ ...p, [key]: val })), [])

  const availableMethods = PRODUCT_METHODS[productType] ?? ['mc']
  const tickers = assets.map((a, i) => a.ticker || `Asset ${i + 1}`)
  const isStructured = productType === 'dual_directional_buffered'
  const showSHAP     = productType === 'worst_of_autocall' && method === 'surrogate'

  return (
    <div className="min-h-screen bg-slate-950">
      {/* ── Header ──────────────────────────────────────────────────────── */}
      <header className="border-b border-slate-800 bg-gradient-to-r from-slate-900 to-slate-950 px-6 py-3 sticky top-0 z-10">
        <div className="max-w-screen-xl mx-auto flex items-center justify-between gap-4">
          <div>
            <h1 className="text-sm font-bold text-white tracking-tight">Derivatives Pricing Suite</h1>
            <p className="text-[11px] text-slate-500 mt-0.5">
              {isStructured
                ? `Dual Directional Buffered · NDX · Static Replication`
                : `${tickers.join(' / ')} · ${assets.length} underlying${assets.length !== 1 ? 's' : ''}`}
            </p>
          </div>

          {/* Method tabs */}
          <div className="flex items-center gap-1.5">
            {availableMethods.map(m => (
              <button
                key={m}
                onClick={() => handleMethodChange(m)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  method === m
                    ? 'bg-amber-600 text-white shadow-lg shadow-amber-900/50'
                    : 'bg-slate-800 text-slate-400 hover:text-white border border-slate-700 hover:border-slate-500'
                }`}
              >
                {METHOD_LABEL[m]}
              </button>
            ))}
          </div>
        </div>
      </header>

      {/* ── Main layout ─────────────────────────────────────────────────── */}
      <main className="max-w-screen-xl mx-auto px-6 py-6">
        <div className="grid grid-cols-[420px_1fr] gap-6 items-start">

          {/* Left sidebar */}
          <aside className="space-y-3 sticky top-[57px]" style={{ maxHeight: 'calc(100vh - 73px)', overflowY: 'auto' }}>
            <ProductSelector selected={productType} onChange={handleProductChange} />
            {isStructured ? (
              <StructuredConfig config={structuredConfig} onChange={handleStructuredChange} />
            ) : (
              <>
                <InputPanel
                  assets={assets}
                  params={market}
                  onAssetChange={handleAssetChange}
                  onAddAsset={handleAddAsset}
                  onRemoveAsset={handleRemoveAsset}
                  onParamChange={handleMarketChange}
                />
                <ProductConfig
                  productType={productType}
                  config={config}
                  onChange={handleConfigChange}
                  method={method}
                />
              </>
            )}
          </aside>

          {/* Right panel */}
          <div className="space-y-4 min-w-0">
            <PricePanel
              result={result}
              loading={loading}
              error={error}
              method={method}
              productType={productType}
              onRunMC={handleRunMC}
            />

            {/* Structured product panels */}
            {isStructured && structuredResult && (
              <>
                <PayoffDiagram result={structuredResult} />
                <ComponentBreakdown result={structuredResult} />
              </>
            )}

            {/* Regular option panels */}
            {!isStructured && (
              <>
                <GreeksPanel
                  greeks={result?.greeks}
                  formulaNote={result?.formula_note}
                  method={method}
                />
                {showSHAP && (
                  <SHAPChart
                    attributions={shapState.attributions}
                    expectedValue={shapState.expectedValue}
                    predictedPrice={shapState.predictedPrice}
                    loading={shapState.loading}
                    tickers={tickers}
                    nAssets={assets.length}
                  />
                )}
                {productType === 'worst_of_autocall' && method === 'surrogate' && (
                  <div className="rounded-xl border border-slate-800 bg-slate-900/40 px-4 py-3">
                    <p className="text-xs text-slate-500 leading-relaxed">
                      <span className="font-semibold text-slate-400">Research: </span>
                      Do SHAP attributions recover financial Greeks (Δ, ν, ρ, Θ)?
                      SHAP values are compared against bump-and-revalue sensitivities from the MC pricer.
                      {assets.length !== 3 && (
                        <span className="ml-1 text-amber-400"> Surrogate + SHAP require exactly 3 assets.</span>
                      )}
                    </p>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </main>
    </div>
  )
}
