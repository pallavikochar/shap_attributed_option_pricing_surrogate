import React from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Cell, ReferenceLine, ResponsiveContainer,
} from 'recharts'
import { Info } from 'lucide-react'

const N_TOP = 10

const COLORS = {
  positive: '#22c55e',
  negative: '#ef4444',
  base:     '#64748b',
  total:    '#3b82f6',
}

function buildFeatureMap(tickers) {
  const labels = tickers.map((t, i) => t || `Asset ${i + 1}`)
  return {
    spot1: `S/K₁ (${labels[0]})`,
    spot2: `S/K₂ (${labels[1] ?? '—'})`,
    spot3: `S/K₃ (${labels[2] ?? '—'})`,
    vol1:  `σ₁ (${labels[0]})`,
    vol2:  `σ₂ (${labels[1] ?? '—'})`,
    vol3:  `σ₃ (${labels[2] ?? '—'})`,
    rho:   'Equicorr ρ',
    rate:  'Rate r',
    div1:  `q₁ (${labels[0]})`,
    div2:  `q₂ (${labels[1] ?? '—'})`,
    div3:  `q₃ (${labels[2] ?? '—'})`,
    ttm:   'TTM',
    _base:  'Base E[f]',
    _total: 'Prediction',
  }
}

/**
 * Build waterfall segments from SHAP attributions.
 *
 * Each segment has:
 *   spacer – transparent bar from 0 to the left edge of the contribution
 *   bar    – colored bar width = |shap|
 *
 * Stacking spacer + bar positions the colored bar at the correct cumulative position.
 */
function buildWaterfallData(attributions, expectedValue, predictedPrice) {
  const topN = attributions.slice(0, N_TOP)

  let cumulative = expectedValue

  // Build feature segments (sorted by |SHAP|, most important first in array)
  // Recharts renders first array item at BOTTOM for layout="vertical",
  // so we reverse so most-important appears at the top visually.
  const segments = topN.map(attr => {
    const start  = cumulative
    const end    = cumulative + attr.shap
    const spacer = Math.min(start, end)
    const bar    = Math.abs(attr.shap)
    cumulative   = end
    return { feature: attr.feature, value: attr.value, shap: attr.shap, spacer, bar, type: attr.shap >= 0 ? 'positive' : 'negative' }
  }).reverse() // most impactful at top → last in array for Recharts

  return [
    // Total bar at bottom (Recharts renders this at top because it's first)
    { feature: '_total', spacer: 0, bar: predictedPrice, shap: predictedPrice, type: 'total' },
    ...segments,
    // Base bar at top (last item → rendered at bottom by Recharts)
    { feature: '_base',  spacer: 0, bar: expectedValue,  shap: expectedValue,  type: 'base'  },
  ]
}

function CustomTooltip({ active, payload, featureMap }) {
  if (!active || !payload?.length) return null
  const d = payload[0]?.payload
  if (!d) return null
  const isSpecial = d.type === 'base' || d.type === 'total'
  const sign = d.shap >= 0 ? '+' : ''
  return (
    <div className="bg-slate-800 border border-slate-600 rounded-xl shadow-2xl px-3 py-2.5 text-xs">
      <p className="font-bold text-slate-200 mb-1">{featureMap[d.feature] ?? d.feature}</p>
      {!isSpecial && (
        <p className="text-slate-400">Input value: <span className="font-mono text-slate-200">{d.value?.toFixed(4)}</span></p>
      )}
      <p className={d.shap >= 0 ? 'text-green-400' : 'text-red-400'}>
        {isSpecial ? 'Value' : 'SHAP'}: <span className="font-mono font-bold">{sign}{d.shap.toFixed(5)}</span>
      </p>
    </div>
  )
}

export default function SHAPChart({ attributions, expectedValue, predictedPrice, loading, tickers = [], nAssets = 3 }) {
  const featureMap = buildFeatureMap(tickers)

  if (nAssets !== 3) {
    return (
      <div className="card">
        <h3 className="label mb-4">SHAP Feature Attributions</h3>
        <div className="h-40 flex flex-col items-center justify-center gap-2">
          <Info size={20} className="text-slate-600" />
          <p className="text-sm text-slate-500">SHAP requires exactly 3 assets</p>
          <p className="text-xs text-slate-600">Currently {nAssets} asset{nAssets !== 1 ? 's' : ''} — remove or add to reach 3</p>
        </div>
      </div>
    )
  }

  if (loading) {
    return (
      <div className="card">
        <h3 className="label mb-4">SHAP Feature Attributions</h3>
        <div className="h-72 flex items-center justify-center">
          <p className="text-sm text-slate-500 animate-pulse">Computing SHAP waterfall…</p>
        </div>
      </div>
    )
  }

  if (!attributions?.length) {
    return (
      <div className="card">
        <h3 className="label mb-4">SHAP Feature Attributions</h3>
        <div className="h-72 flex flex-col items-center justify-center gap-2">
          <Info size={20} className="text-slate-600" />
          <p className="text-sm text-slate-500">
            {nAssets === 3 ? 'Awaiting model — run the training pipeline to enable SHAP' : `Requires 3 assets (got ${nAssets})`}
          </p>
        </div>
      </div>
    )
  }

  const data = buildWaterfallData(attributions, expectedValue, predictedPrice)

  // X-axis domain: cover all possible cumulative values
  const allVals = data.map(d => d.spacer).concat(data.map(d => d.spacer + d.bar))
  const minX = Math.min(...allVals)
  const maxX = Math.max(...allVals)
  const pad  = (maxX - minX) * 0.08
  const domain = [Math.max(0, minX - pad), maxX + pad]

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="label">SHAP Feature Attributions</h3>
          <p className="text-xs text-slate-500 mt-1">
            {expectedValue?.toFixed(4)} <span className="text-slate-600">→</span> {predictedPrice?.toFixed(4)}
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-3 rounded-sm bg-green-500" />
            <span className="text-slate-400">Increases price</span>
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-3 rounded-sm bg-red-500" />
            <span className="text-slate-400">Decreases price</span>
          </span>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={Math.max(300, data.length * 32)}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 4, right: 50, bottom: 4, left: 120 }}
          barSize={18}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
          <XAxis
            type="number"
            domain={domain}
            tickFormatter={v => v.toFixed(3)}
            tick={{ fontSize: 10, fill: '#64748b' }}
            axisLine={{ stroke: '#334155' }}
            tickLine={{ stroke: '#334155' }}
          />
          <YAxis
            type="category"
            dataKey="feature"
            tickFormatter={f => featureMap[f] ?? f}
            tick={{ fontSize: 11, fill: '#94a3b8' }}
            width={118}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip content={<CustomTooltip featureMap={featureMap} />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />

          {/* Transparent spacer — positions the colored bar at the right cumulative offset */}
          <Bar dataKey="spacer" stackId="wf" fill="transparent" isAnimationActive={false} />

          {/* Colored contribution bar */}
          <Bar dataKey="bar" stackId="wf" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {data.map((d, i) => (
              <Cell key={i} fill={COLORS[d.type]} fillOpacity={d.type === 'base' || d.type === 'total' ? 0.6 : 0.85} />
            ))}
          </Bar>

          {/* Reference line at prediction value */}
          {predictedPrice != null && (
            <ReferenceLine x={predictedPrice} stroke="#3b82f6" strokeDasharray="4 3" strokeWidth={1} />
          )}
        </BarChart>
      </ResponsiveContainer>

      <p className="mt-2 text-xs text-slate-600 text-center">
        Waterfall: base value + top {Math.min(N_TOP, attributions.length)} features by |SHAP| = predicted price
      </p>
    </div>
  )
}
