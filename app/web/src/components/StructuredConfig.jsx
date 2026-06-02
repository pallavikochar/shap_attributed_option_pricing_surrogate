import React, { useState } from 'react'
import CollapsibleCard from './CollapsibleCard'

// ── Reusable slider ───────────────────────────────────────────────────────────

function Slider({ label, sub, value, min, max, step, fmt, onChange, accentColor }) {
  const pct    = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100))
  const accent = accentColor ?? '#f59e0b'
  return (
    <div className="flex items-center gap-3 py-1">
      <div className="w-32 shrink-0">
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
      <span className="w-16 text-right text-xs font-mono font-bold text-slate-200 shrink-0">
        {fmt(value)}
      </span>
    </div>
  )
}

// ── Numeric text box ──────────────────────────────────────────────────────────

function NumericInput({ label, value, onChange, fmt, parse, min, max }) {
  const [raw, setRaw] = useState(null)
  const display = raw !== null ? raw : fmt(value)
  return (
    <div className="flex items-center gap-3 py-1">
      <span className="w-32 text-xs text-slate-400 shrink-0">{label}</span>
      <input
        type="text"
        value={display}
        onChange={e => setRaw(e.target.value)}
        onBlur={() => {
          const v = parse(raw ?? fmt(value))
          if (!isNaN(v) && v >= min && v <= max) onChange(v)
          setRaw(null)
        }}
        className="flex-1 bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1
                   text-xs font-mono text-slate-200 focus:outline-none focus:border-amber-500/60"
      />
    </div>
  )
}

// ── Date input row ────────────────────────────────────────────────────────────

function DateInput({ label, value, onChange, accentBorder = 'focus:border-amber-500/60' }) {
  return (
    <div className="flex items-center gap-3 py-1">
      <span className="w-32 text-xs text-slate-400 shrink-0">{label}</span>
      <input
        type="date"
        value={value ?? ''}
        onChange={e => onChange(e.target.value)}
        className={`flex-1 bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1
                    text-xs font-mono text-slate-300 focus:outline-none ${accentBorder}
                    [color-scheme:dark]`}
      />
    </div>
  )
}

// ── Date section ─────────────────────────────────────────────────────────────

function DatesSection({ config, onChange }) {
  const [newLabel, setNewLabel] = useState('')
  const [newDate,  setNewDate]  = useState('')

  const ttmFromDates = config.use_dates && config.trade_date && config.maturity_date
    ? Math.max(0, (new Date(config.maturity_date) - new Date(config.trade_date)) / (365.25 * 86400_000))
    : null

  function addDate() {
    if (!newLabel.trim() || !newDate) return
    onChange('extra_dates', [...(config.extra_dates ?? []), { label: newLabel.trim(), date: newDate }])
    setNewLabel('')
    setNewDate('')
  }

  function removeDate(i) {
    onChange('extra_dates', (config.extra_dates ?? []).filter((_, j) => j !== i))
  }

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-2">
        <h3 className="label">Date Schedule</h3>
        <button
          onClick={() => onChange('use_dates', !config.use_dates)}
          className={`text-[10px] px-2.5 py-1 rounded-lg border transition-colors ${
            config.use_dates
              ? 'border-amber-500/40 bg-amber-500/10 text-amber-400'
              : 'border-slate-700 text-slate-500 hover:text-amber-400 hover:border-amber-500/40'
          }`}
        >
          {config.use_dates ? 'Using Calendar Dates' : 'Use Calendar Dates'}
        </button>
      </div>

      {config.use_dates ? (
        <>
          <DateInput label="T₀  Trade Date"    value={config.trade_date}    onChange={v => onChange('trade_date', v)} />
          <DateInput label="Tₙ  Maturity Date" value={config.maturity_date} onChange={v => onChange('maturity_date', v)}
            accentBorder="focus:border-emerald-500/60" />

          {ttmFromDates !== null && (
            <div className="flex items-center gap-3 py-1">
              <span className="w-32 text-[10px] text-slate-600 shrink-0">Computed TTM</span>
              <span className="text-xs font-mono text-emerald-400">
                {ttmFromDates.toFixed(4)}y &nbsp;({Math.round(ttmFromDates * 365.25)} days)
              </span>
            </div>
          )}

          {/* Extra user-defined dates */}
          {(config.extra_dates ?? []).length > 0 && (
            <div className="mt-2 space-y-0.5">
              <p className="text-[10px] text-slate-600 uppercase tracking-widest mb-1">Additional Dates</p>
              {(config.extra_dates ?? []).map((d, i) => (
                <div key={i} className="flex items-center gap-2 py-0.5">
                  <span className="w-32 text-xs font-mono text-slate-400 shrink-0 truncate">{d.label}</span>
                  <span className="flex-1 text-xs font-mono text-slate-300">{d.date}</span>
                  <button
                    onClick={() => removeDate(i)}
                    className="text-[10px] text-slate-600 hover:text-red-400 transition-colors px-1"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Add date row */}
          <div className="mt-2 flex items-center gap-2">
            <input
              type="text"
              placeholder="Label (e.g. T₁ Obs)"
              value={newLabel}
              onChange={e => setNewLabel(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && addDate()}
              className="w-32 shrink-0 bg-slate-800 border border-slate-700 rounded-lg px-2 py-1
                         text-xs text-slate-300 placeholder:text-slate-600
                         focus:outline-none focus:border-amber-500/40"
            />
            <input
              type="date"
              value={newDate}
              onChange={e => setNewDate(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && addDate()}
              className="flex-1 bg-slate-800 border border-slate-700 rounded-lg px-2 py-1
                         text-xs font-mono text-slate-300 focus:outline-none focus:border-amber-500/40
                         [color-scheme:dark]"
            />
            <button
              onClick={addDate}
              className="shrink-0 text-xs px-2.5 py-1 rounded-lg border border-amber-600/40
                         bg-amber-500/10 text-amber-400 hover:bg-amber-500/20 transition-colors"
            >
              +Add
            </button>
          </div>

          <p className="text-[10px] text-slate-600 mt-2 leading-relaxed">
            Add observation dates, barrier test dates, or coupon payment dates as needed by the term sheet.
          </p>
        </>
      ) : (
        <>
          <Slider label="Time to Maturity" value={config.ttm}
            min={0.25} max={5.00} step={0.25} fmt={v => `${v.toFixed(2)}y`}
            onChange={v => onChange('ttm', v)} accentColor="#6366f1" />
          <p className="text-[10px] text-slate-600 mt-1">
            Or switch to calendar dates to enter T₀, Tₙ and additional observation dates.
          </p>
        </>
      )}
    </div>
  )
}

// ── Main component ────────────────────────────────────────────────────────────

export default function StructuredConfig({ config, onChange }) {
  const [showSmile, setShowSmile] = useState(false)

  const pct  = v => `${(v * 100).toFixed(1)}%`
  const dec4 = v => v.toFixed(4)

  return (
    <div className="space-y-3">

      {/* Date schedule first — central to term sheet */}
      <DatesSection config={config} onChange={onChange} />

      {/* Market inputs */}
      <CollapsibleCard title="Market Parameters">
        <Slider label="Risk-Free Rate" value={config.rate}
          min={0.00} max={0.10} step={0.001} fmt={pct}
          onChange={v => onChange('rate', v)} accentColor="#6366f1" />
        <Slider label="Dividend Yield" value={config.div_yield}
          min={0.00} max={0.05} step={0.001} fmt={pct}
          onChange={v => onChange('div_yield', v)} accentColor="#6366f1" />
        <Slider label="Flat Vol σ" value={config.vol}
          min={0.05} max={0.60} step={0.01} fmt={pct}
          onChange={v => onChange('vol', v)} accentColor="#8b5cf6" />
      </CollapsibleCard>

      {/* Structure parameters */}
      <CollapsibleCard title="Structure Parameters">
        <Slider label="Buffer" sub="e.g. 10%" value={config.buffer}
          min={0.05} max={0.30} step={0.01} fmt={pct}
          onChange={v => onChange('buffer', v)} accentColor="#f59e0b" />

        <div className="flex items-center gap-3 py-0.5 mb-1">
          <span className="w-32 text-[10px] text-slate-600 shrink-0">Buffer level B</span>
          <span className="text-[10px] font-mono text-amber-400/70">
            = {(1 - config.buffer).toFixed(2)} × S₀
          </span>
        </div>

        <Slider label="Cap Level" sub="×S₀" value={config.cap}
          min={1.02} max={1.50} step={0.005} fmt={dec4}
          onChange={v => onChange('cap', v)} accentColor="#10b981" />
        <Slider label="Min Payment" sub="fraction" value={config.min_payment}
          min={0.00} max={0.30} step={0.01} fmt={pct}
          onChange={v => onChange('min_payment', v)} accentColor="#f97316" />
        <Slider label="Participation" sub="upside" value={config.participation}
          min={0.50} max={1.50} step={0.05} fmt={pct}
          onChange={v => onChange('participation', v)} accentColor="#06b6d4" />
      </CollapsibleCard>

      {/* Pricing / Issue */}
      <CollapsibleCard title="Pricing & Terms">
        <NumericInput label="Notional $"    value={config.notional}
          fmt={v => v.toFixed(2)} parse={parseFloat} min={100} max={1e7}
          onChange={v => onChange('notional', v)} />
        <NumericInput label="Issue Price $" value={config.issue_price}
          fmt={v => v.toFixed(2)} parse={parseFloat} min={0.01} max={1e7}
          onChange={v => onChange('issue_price', v)} />
        <NumericInput label="Issuer Est. $" value={config.issuer_estimate}
          fmt={v => v.toFixed(2)} parse={parseFloat} min={0.01} max={1e7}
          onChange={v => onChange('issuer_estimate', v)} />
      </CollapsibleCard>

      {/* Vol smile overrides */}
      <CollapsibleCard title="Vol Smile Overrides" defaultOpen={false}>
        <p className="text-[10px] text-slate-600 mb-2 leading-relaxed">
          Per-strike IV overrides — leave blank to use flat σ for all strikes.
        </p>
        {[
          { key: 'vol_at_buffer', label: 'σ at Buffer', hint: `K=${(1 - config.buffer).toFixed(2)}` },
          { key: 'vol_at_atm',    label: 'σ at ATM',    hint: 'K=1.00' },
          { key: 'vol_at_cap',    label: 'σ at Cap',    hint: `K=${config.cap.toFixed(4)}` },
        ].map(({ key, label, hint }) => (
          <div key={key} className="flex items-center gap-3 py-1">
            <div className="w-32 shrink-0">
              <span className="text-xs text-slate-400">{label}</span>
              <span className="ml-1 text-[10px] text-slate-600">{hint}</span>
            </div>
            <input
              type="number" step="0.01" min="0.01" max="1.50"
              placeholder={`${(config.vol * 100).toFixed(0)}% (flat)`}
              value={config[key] !== null && config[key] !== undefined
                ? (config[key] * 100).toFixed(1) : ''}
              onChange={e => {
                const v = e.target.value === '' ? null : parseFloat(e.target.value) / 100
                onChange(key, v)
              }}
              className="flex-1 bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1
                         text-xs font-mono text-slate-200 focus:outline-none focus:border-amber-500/60
                         placeholder:text-slate-600"
            />
            <span className="text-[10px] text-slate-600 w-4">%</span>
          </div>
        ))}
      </CollapsibleCard>

    </div>
  )
}
