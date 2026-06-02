import React from 'react'

const GREEK_META = {
  'Δ (delta)':        { symbol: 'Δ', name: 'Delta',      desc: 'Price sensitivity to spot' },
  'Γ (gamma)':        { symbol: 'Γ', name: 'Gamma',      desc: 'Delta sensitivity to spot' },
  'ν (vega)':         { symbol: 'ν', name: 'Vega',       desc: 'Sensitivity to +1pp vol' },
  'Θ (theta)':        { symbol: 'Θ', name: 'Theta',      desc: 'Time decay per calendar day' },
  'ρ (rho)':          { symbol: 'ρ', name: 'Rho',        desc: 'Sensitivity to +1pp rate' },
  'Δ₁ (−N(d2))':     { symbol: 'Δ₁', name: 'Delta₁',   desc: 'Sensitivity to asset 1' },
  'Δ₂ (+N(d1))':     { symbol: 'Δ₂', name: 'Delta₂',   desc: 'Sensitivity to asset 2' },
  'σ₃ (spread vol)': { symbol: 'σ₃', name: 'Spread vol', desc: '√(σ₁²+σ₂²-2ρσ₁σ₂)' },
  'σ_eff (= σY/2)':  { symbol: 'σₑ', name: 'Eff vol',   desc: 'σY/2 for geo-avg' },
  'σY':              { symbol: 'σY', name: 'Combined σ',  desc: '√(σ₁²+σ₂²+2ρσ₁σ₂)' },
  'r1 (growth)':     { symbol: 'r₁', name: 'r(0,T₂)',   desc: 'Spot rate for forward growth' },
  'r2 (fwd disc.)':  { symbol: 'r₂', name: 'Fwd rate',  desc: 'F₀(T₁,T₃) for discounting' },
  'F(0,T1,T3)':      { symbol: 'F',  name: 'Fwd OIS',   desc: 'Forward OIS rate' },
}

function GreekCard({ label, value }) {
  const meta = GREEK_META[label]
  const symbol = meta?.symbol ?? label.split(' ')[0]
  const name = meta?.name ?? label
  const sign = value > 0 ? '+' : ''
  const color = label.includes('Θ') ? 'text-red-400' : label.includes('Δ') ? 'text-blue-300' : 'text-indigo-300'

  return (
    <div
      className="rounded-xl bg-slate-800/70 border border-slate-700/50 px-3 py-2.5 text-center cursor-default"
      title={meta?.desc ?? label}
    >
      <div className={`text-sm font-bold font-mono tabular-nums leading-tight ${color}`}>
        {sign}{value.toFixed(4)}
      </div>
      <div className="text-[10px] text-slate-500 mt-0.5 leading-tight">
        <span className="font-semibold text-slate-400">{symbol}</span>
        {' '}
        {name}
      </div>
    </div>
  )
}

export default function GreeksPanel({ greeks, formulaNote, method }) {
  if (!greeks || Object.keys(greeks).length === 0) return null

  return (
    <div className="card">
      <div className="flex items-start justify-between mb-3 gap-3">
        <h3 className="label shrink-0">Greeks</h3>
        {formulaNote && (
          <p className="text-[10px] text-slate-600 font-mono leading-relaxed text-right truncate max-w-sm" title={formulaNote}>
            {formulaNote}
          </p>
        )}
      </div>
      <div className="grid grid-cols-3 sm:grid-cols-4 gap-2">
        {Object.entries(greeks).map(([k, v]) => (
          <GreekCard key={k} label={k} value={v} />
        ))}
      </div>
    </div>
  )
}
