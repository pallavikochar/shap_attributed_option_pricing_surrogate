import React from 'react'

const PARAMS_FOR = {
  vanilla_call: ['strike', 'exercise', 'ois'],
  vanilla_put:  ['strike', 'exercise', 'ois'],
  digital_call: ['strike', 'digital_amount'],
  digital_put:  ['strike', 'digital_amount'],
  barrier_down_in_call:  ['strike', 'barrier'],
  barrier_down_out_call: ['strike', 'barrier'],
  barrier_up_in_call:    ['strike', 'barrier'],
  barrier_up_out_call:   ['strike', 'barrier'],
  barrier_down_in_put:   ['strike', 'barrier'],
  barrier_down_out_put:  ['strike', 'barrier'],
  exchange_option:    [],
  geometric_avg_call: ['strike'],
  geometric_avg_put:  ['strike'],
  fx_call:     ['strike', 'r_foreign'],
  fx_put:      ['strike', 'r_foreign'],
  quanto_call: ['strike', 'r_foreign', 'quanto_fx_vol', 'quanto_rho'],
  quanto_put:  ['strike', 'r_foreign', 'quanto_fx_vol', 'quanto_rho'],
  asian_avg_call:      ['strike', 'n_obs'],
  asian_avg_put:       ['strike', 'n_obs'],
  callable_yield_note: ['strike', 'coupon', 'n_obs'],
  worst_of_autocall:      ['barrier', 'coupon', 'n_obs'],
  trigger_jump_worst_of:  ['barrier', 'upside_pct', 'n_obs', 'n_avg_dates'],
}

function Slider({ label, sub, value, min, max, step, fmt, onChange, accentColor }) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100))
  const accent = accentColor ?? '#6366f1'
  return (
    <div className="flex items-center gap-3 py-1">
      <div className="w-28 shrink-0">
        <span className="text-xs text-slate-400">{label}</span>
        {sub && <span className="ml-1 text-[10px] text-slate-600">{sub}</span>}
      </div>
      <div className="relative flex-1">
        <input
          type="range" min={min} max={max} step={step} value={value}
          onChange={e => onChange(parseFloat(e.target.value))}
          className="slider"
          style={{ background: `linear-gradient(to right, ${accent} ${pct}%, #1e293b ${pct}%)` }}
        />
      </div>
      <span className="w-14 text-right text-xs font-mono font-bold text-slate-200 shrink-0">
        {fmt(value)}
      </span>
    </div>
  )
}

function Toggle({ label, value, options, onChange }) {
  return (
    <div className="flex items-center gap-3 py-1">
      <span className="w-28 text-xs text-slate-400 shrink-0">{label}</span>
      <div className="flex rounded-lg overflow-hidden border border-slate-700 text-xs">
        {options.map(opt => (
          <button
            key={opt.value}
            onClick={() => onChange(opt.value)}
            className={`px-3 py-1 transition-colors ${
              value === opt.value
                ? 'bg-indigo-600 text-white font-semibold'
                : 'bg-slate-800 text-slate-400 hover:text-slate-200'
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>
    </div>
  )
}

function OISSection({ config, onChange }) {
  if (!config.use_4date) {
    return (
      <div className="flex items-center gap-3 py-1">
        <span className="w-28 text-xs text-slate-400 shrink-0">4-Date OIS</span>
        <button
          onClick={() => onChange('use_4date', true)}
          className="text-xs px-2.5 py-1 rounded-lg border border-slate-700 text-slate-500
                     hover:text-indigo-400 hover:border-indigo-600/50 transition-colors"
        >
          Enable
        </button>
        <span className="text-[10px] text-slate-600">FIN513 §3</span>
      </div>
    )
  }
  return (
    <div className="border border-indigo-500/20 rounded-lg p-2.5 bg-indigo-950/20 mt-1">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold text-indigo-400">4-Date OIS Convention (FIN513 §3)</span>
        <button
          onClick={() => onChange('use_4date', false)}
          className="text-[10px] text-slate-600 hover:text-red-400 transition-colors"
        >
          Disable
        </button>
      </div>
      <p className="text-[10px] text-slate-600 mb-2 leading-relaxed">
        r₁ = r(0,T₂) for drift · r₂ = F₀(T₁,T₃) for discount
      </p>
      {[
        { key: 'ois_t1',   label: 'T₁ (settle)',  min: 0,    max: 0.5,  step: 0.01,  fmt: v => `${v.toFixed(2)}y` },
        { key: 'ois_t2',   label: 'T₂ (value)',   min: 0.01, max: 2,    step: 0.01,  fmt: v => `${v.toFixed(2)}y` },
        { key: 'ois_t3',   label: 'T₃ (mature)',  min: 0.25, max: 2,    step: 0.01,  fmt: v => `${v.toFixed(2)}y` },
        { key: 'ois_r_t1', label: 'r(0,T₁)',      min: 0,    max: 0.15, step: 0.005, fmt: v => `${(v*100).toFixed(1)}%` },
        { key: 'ois_r_t2', label: 'r(0,T₂)',      min: 0,    max: 0.15, step: 0.005, fmt: v => `${(v*100).toFixed(1)}%` },
        { key: 'ois_r_t3', label: 'r(0,T₃)',      min: 0,    max: 0.15, step: 0.005, fmt: v => `${(v*100).toFixed(1)}%` },
      ].map(f => (
        <Slider
          key={f.key}
          label={f.label}
          value={config[f.key] ?? 0.05}
          min={f.min} max={f.max} step={f.step} fmt={f.fmt}
          onChange={v => onChange(f.key, v)}
          accentColor="#818cf8"
        />
      ))}
    </div>
  )
}

const BINOMIAL_NOTES = {
  CRR:  { label: 'Cox-Ross-Rubinstein',  note: 'u=e^{σ√Δt}, d=1/u — standard symmetric tree, O(1/N) convergence' },
  LR:   { label: 'Leisen-Reimer',        note: 'Peizer-Pratt inversion of N(d₁), N(d₂) — O(1/N²) for Europeans; odd N best' },
  JR:   { label: 'Jarrow-Rudd',          note: 'Equal-probability tree q=½, drift embedded in u and d' },
  Tian: { label: 'Tian 3rd-moment',      note: 'Third-moment matching: V=e^{σ²Δt}, better near-barrier accuracy' },
}

function BinomialMethodNote({ method }) {
  const info = BINOMIAL_NOTES[method]
  if (!info) return null
  return (
    <div className="rounded-lg bg-violet-950/20 border border-violet-500/20 px-3 py-2 my-1">
      <p className="text-[10px] font-semibold text-violet-400">{info.label}</p>
      <p className="text-[10px] text-slate-500 mt-0.5 leading-relaxed font-mono">{info.note}</p>
    </div>
  )
}

export default function ProductConfig({ productType, config, onChange, method }) {
  const [open, setOpen] = React.useState(true)
  const params = PARAMS_FOR[productType] ?? ['strike']
  const hasContent = params.length > 0 || method === 'binomial'
  if (!hasContent && productType !== 'exchange_option') return null

  return (
    <div className="card">
      <button
        onClick={() => setOpen(o => !o)}
        className="w-full flex items-center justify-between group"
      >
        <h3 className="label">Contract Parameters</h3>
        <span className="text-slate-600 group-hover:text-slate-400 transition-colors">
          {open
            ? <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="6 9 12 15 18 9"/></svg>
            : <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="9 18 15 12 9 6"/></svg>
          }
        </span>
      </button>
      {!open && null}
      {open && <div className="mt-3">

      {productType === 'exchange_option' && (
        <p className="text-xs text-slate-500 pb-1">
          Payoff: max(S₂ − S₁, 0) — no strike needed (Margrabe 1978).
        </p>
      )}

      {params.includes('strike') && (
        <Slider label="Strike K" sub="×spot" value={config.strike ?? 1.0}
          min={0.50} max={1.50} step={0.01} fmt={v => v.toFixed(2)}
          onChange={v => onChange('strike', v)} />
      )}
      {params.includes('barrier') && (
        <Slider label="Barrier B" sub="×spot" value={config.barrier ?? 0.70}
          min={0.30} max={1.20} step={0.01} fmt={v => v.toFixed(2)}
          onChange={v => onChange('barrier', v)} accentColor="#f97316" />
      )}
      {params.includes('digital_amount') && (
        <Slider label="Payout A" value={config.digital_amount ?? 1.0}
          min={0.50} max={2.00} step={0.10} fmt={v => v.toFixed(1)}
          onChange={v => onChange('digital_amount', v)} accentColor="#8b5cf6" />
      )}
      {params.includes('r_foreign') && (
        <Slider label="Foreign Rate rₚ" value={config.r_foreign ?? 0.03}
          min={0.00} max={0.10} step={0.005} fmt={v => `${(v*100).toFixed(1)}%`}
          onChange={v => onChange('r_foreign', v)} accentColor="#14b8a6" />
      )}
      {params.includes('quanto_fx_vol') && (
        <Slider label="FX Vol σₑ" value={config.quanto_fx_vol ?? 0.15}
          min={0.05} max={0.40} step={0.01} fmt={v => `${(v*100).toFixed(0)}%`}
          onChange={v => onChange('quanto_fx_vol', v)} accentColor="#14b8a6" />
      )}
      {params.includes('quanto_rho') && (
        <Slider label="ρ(S,e)" value={config.quanto_rho ?? 0.30}
          min={-0.90} max={0.90} step={0.05} fmt={v => v.toFixed(2)}
          onChange={v => onChange('quanto_rho', v)} accentColor="#14b8a6" />
      )}
      {params.includes('coupon') && (
        <Slider label="Coupon" value={config.coupon ?? 0.035}
          min={0.01} max={0.12} step={0.005} fmt={v => `${(v*100).toFixed(1)}%`}
          onChange={v => onChange('coupon', v)} accentColor="#f59e0b" />
      )}
      {params.includes('n_obs') && (
        <Slider label="Obs Steps" value={config.n_obs ?? 8}
          min={4} max={52} step={1} fmt={v => `${v}`}
          onChange={v => onChange('n_obs', Math.round(v))} />
      )}
      {params.includes('n_avg_dates') && (
        <Slider label="Avg Dates" sub="final window" value={config.n_avg_dates ?? 5}
          min={1} max={20} step={1} fmt={v => `${v}`}
          onChange={v => onChange('n_avg_dates', Math.round(v))} accentColor="#f59e0b" />
      )}
      {params.includes('upside_pct') && (
        <Slider label="Upside %" sub="fixed return" value={config.upside_pct ?? 0.1145}
          min={0.01} max={0.40} step={0.005} fmt={v => `${(v*100).toFixed(2)}%`}
          onChange={v => onChange('upside_pct', v)} accentColor="#10b981" />
      )}
      {params.includes('exercise') && (
        <Toggle
          label="Exercise"
          value={config.exercise ?? 'european'}
          options={[
            { value: 'european', label: 'European' },
            { value: 'american', label: 'American' },
          ]}
          onChange={v => onChange('exercise', v)}
        />
      )}
      {method === 'binomial' && (
        <>
          <Toggle
            label="Tree Method"
            value={config.binomial_method ?? 'CRR'}
            options={[
              { value: 'CRR',  label: 'CRR' },
              { value: 'LR',   label: 'LR' },
              { value: 'JR',   label: 'JR' },
              { value: 'Tian', label: 'Tian' },
            ]}
            onChange={v => onChange('binomial_method', v)}
          />
          <div className="ml-0 pl-0">
            <BinomialMethodNote method={config.binomial_method ?? 'CRR'} />
          </div>
          <Slider label="Steps N" value={config.n_steps ?? 200}
            min={50} max={500} step={50} fmt={v => `${v}`}
            onChange={v => onChange('n_steps', Math.round(v))} accentColor="#8b5cf6" />
        </>
      )}
      {params.includes('ois') && (
        <OISSection config={config} onChange={onChange} />
      )}
      </div>}
    </div>
  )
}
