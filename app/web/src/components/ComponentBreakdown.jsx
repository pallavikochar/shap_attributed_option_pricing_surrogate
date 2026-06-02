import React, { useState } from 'react'

const KIND_LABELS = {
  zcb:          'Zero Coupon Bond',
  forward:      'Forward',
  digital_call: 'Digital Call',
  call:         'Vanilla Call',
  put:          'Vanilla Put',
}

function SensitivityTable({ sensitivity }) {
  if (!sensitivity) return null
  const rows = [
    { label: 'Vega (flat +1pp)',  val: sensitivity['vega_flat_+1pp'],   color: 'text-blue-400' },
    { label: 'Vega (flat −1pp)',  val: sensitivity['vega_flat_-1pp'],   color: 'text-blue-400' },
    { label: 'Rho (+50 bps)',     val: sensitivity['rho_+50bps'],       color: 'text-indigo-400' },
    { label: 'Rho (−50 bps)',     val: sensitivity['rho_-50bps'],       color: 'text-indigo-400' },
    { label: 'Div (+25 bps)',     val: sensitivity['div_+25bps'],       color: 'text-teal-400' },
    { label: 'Div (−25 bps)',     val: sensitivity['div_-25bps'],       color: 'text-teal-400' },
    { label: 'σ_buffer +1pp',     val: sensitivity['vega_buffer_+1pp'], color: 'text-amber-400' },
    { label: 'σ_ATM +1pp',       val: sensitivity['vega_atm_+1pp'],    color: 'text-amber-400' },
    { label: 'σ_cap +1pp',       val: sensitivity['vega_cap_+1pp'],    color: 'text-amber-400' },
  ].filter(r => r.val !== undefined && r.val !== null)

  return (
    <div className="mt-3 border-t border-slate-800 pt-3">
      <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500 mb-2">Sensitivity ($ Δ per bump)</p>
      <div className="grid grid-cols-3 gap-1.5">
        {rows.map(r => (
          <div key={r.label} className="rounded-lg bg-slate-800/40 border border-slate-700/40 px-2.5 py-1.5">
            <p className="text-[10px] text-slate-500">{r.label}</p>
            <p className={`text-xs font-mono font-bold mt-0.5 ${r.val >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
              {r.val >= 0 ? '+' : ''}{r.val?.toFixed(4)}
            </p>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function ComponentBreakdown({ result }) {
  const [showSensitivity, setShowSensitivity] = useState(false)

  if (!result) return null

  const { fair_value, issue_price, issuer_estimate, premium, components, params } = result

  const premiumPct = issue_price > 0 ? ((premium / issue_price) * 100).toFixed(2) : '—'

  return (
    <div className="card space-y-4">
      {/* Fair value header */}
      <div className="flex items-start justify-between">
        <div>
          <h3 className="label mb-1">Static Replication Breakdown</h3>
          <p className="text-[10px] text-slate-600 leading-relaxed">
            f(x) = M·e^(−rT) + e^(−qT) + D·DigCall(B) − 2·Call(B) + 2·Call(1) − π·Call(C)
          </p>
        </div>
        <div className="text-right shrink-0">
          <p className="text-[10px] text-slate-500">Fair Value</p>
          <p className="text-xl font-bold text-amber-400 font-mono">${fair_value?.toFixed(2)}</p>
        </div>
      </div>

      {/* Pricing summary row */}
      <div className="grid grid-cols-3 gap-3">
        {[
          { label: 'Issue Price',     val: `$${issue_price?.toFixed(2)}`,     color: 'text-slate-200' },
          { label: 'Issuer Estimate', val: `$${issuer_estimate?.toFixed(2)}`,  color: 'text-indigo-300' },
          { label: 'Embedded Fee',    val: `$${premium?.toFixed(2)} (${premiumPct}%)`, color: premium > 0 ? 'text-red-400' : 'text-emerald-400' },
        ].map(item => (
          <div key={item.label} className="rounded-lg bg-slate-800/50 border border-slate-700/50 px-3 py-2 text-center">
            <p className="text-[10px] text-slate-500">{item.label}</p>
            <p className={`text-sm font-bold font-mono mt-0.5 ${item.color}`}>{item.val}</p>
          </div>
        ))}
      </div>

      {/* Component table */}
      <div className="overflow-x-auto rounded-lg border border-slate-800">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-800 bg-slate-900/50">
              {['Component', 'Pos', 'Qty', 'Strike', 'Vol', 'Unit Price', 'Net Value'].map(h => (
                <th key={h} className="px-3 py-2 text-left text-[10px] font-semibold text-slate-500 uppercase tracking-wider whitespace-nowrap">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            {components?.map((c, i) => {
              const isLong = c.position === 'long'
              return (
                <tr key={i} className="hover:bg-slate-800/30 transition-colors">
                  <td className="px-3 py-2 text-slate-300 font-medium">{c.label}</td>
                  <td className="px-3 py-2">
                    <span className={`text-[10px] font-bold uppercase tracking-wide ${isLong ? 'text-emerald-400' : 'text-red-400'}`}>
                      {c.position}
                    </span>
                  </td>
                  <td className="px-3 py-2 font-mono text-slate-400">
                    {c.quantity >= 0 ? '+' : ''}{c.quantity.toFixed(3)}
                  </td>
                  <td className="px-3 py-2 font-mono text-slate-400">
                    {c.strike === 0 ? '—' : c.strike.toFixed(4)}
                  </td>
                  <td className="px-3 py-2 font-mono text-slate-400">
                    {c.vol === 0 ? '—' : `${(c.vol * 100).toFixed(1)}%`}
                  </td>
                  <td className="px-3 py-2 font-mono text-slate-300">{c.unit_price.toFixed(6)}</td>
                  <td className={`px-3 py-2 font-mono font-bold ${c.notional_value >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                    {c.notional_value >= 0 ? '+' : ''}${c.notional_value.toFixed(2)}
                  </td>
                </tr>
              )
            })}
          </tbody>
          <tfoot>
            <tr className="border-t border-slate-700 bg-slate-900/60">
              <td colSpan={6} className="px-3 py-2 text-xs font-semibold text-slate-400">Total (Fair Value)</td>
              <td className="px-3 py-2 font-mono font-bold text-amber-400">${fair_value?.toFixed(2)}</td>
            </tr>
          </tfoot>
        </table>
      </div>

      {/* Params debug row */}
      <div className="flex items-center gap-3 flex-wrap text-[10px] text-slate-600 font-mono">
        {params && [
          `r=${(params.r*100).toFixed(2)}%`,
          `q=${(params.q*100).toFixed(2)}%`,
          `T=${params.T}y`,
          `B=${params.B}`,
          `C=${params.C}`,
          `D=${params.D?.toFixed(4)}`,
          `σ_flat=${(params.vol_flat*100).toFixed(1)}%`,
        ].map(s => <span key={s}>{s}</span>)}
      </div>

      {/* Sensitivity toggle */}
      <div>
        <button
          onClick={() => setShowSensitivity(s => !s)}
          className="text-[10px] text-slate-600 hover:text-amber-400 transition-colors underline-offset-2 hover:underline"
        >
          {showSensitivity ? 'Hide sensitivity' : 'Show sensitivity analysis'}
        </button>
        {showSensitivity && <SensitivityTable sensitivity={result.sensitivity} />}
      </div>
    </div>
  )
}
