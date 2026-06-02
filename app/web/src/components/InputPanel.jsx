import React, { useState } from 'react'
import { Plus, X, ChevronDown, ChevronRight } from 'lucide-react'

const ASSET_COLORS = [
  { ring: 'ring-blue-500/40',   label: 'text-blue-400',   dot: 'bg-blue-400'   },
  { ring: 'ring-violet-500/40', label: 'text-violet-400', dot: 'bg-violet-400' },
  { ring: 'ring-emerald-500/40',label: 'text-emerald-400',dot: 'bg-emerald-400'},
  { ring: 'ring-amber-500/40',  label: 'text-amber-400',  dot: 'bg-amber-400'  },
  { ring: 'ring-rose-500/40',   label: 'text-rose-400',   dot: 'bg-rose-400'   },
]

function getColor(i) {
  return ASSET_COLORS[i % ASSET_COLORS.length]
}

function Slider({ label, value, min, max, step, fmt, onChange, color }) {
  const pct = ((value - min) / (max - min)) * 100
  return (
    <div className="flex items-center gap-3 py-1">
      <span className={`w-24 text-xs shrink-0 ${color ?? 'text-slate-400'}`}>{label}</span>
      <div className="relative flex-1">
        <input
          type="range"
          min={min} max={max} step={step}
          value={value}
          onChange={e => onChange(parseFloat(e.target.value))}
          className="slider"
          style={{ background: `linear-gradient(to right, #3b82f6 ${pct}%, #1e293b ${pct}%)` }}
        />
      </div>
      <span className="w-14 text-right text-xs font-mono font-bold text-slate-200 shrink-0">
        {fmt(value)}
      </span>
    </div>
  )
}

function AssetCard({ asset, index, onChange, onRemove, canRemove }) {
  const [open, setOpen] = useState(true)
  const c = getColor(index)
  return (
    <div className={`card ring-1 ${c.ring}`}>
      <div className="flex items-center justify-between">
        <button
          onClick={() => setOpen(o => !o)}
          className="flex items-center gap-2 flex-1 group"
        >
          <span className={`inline-block w-2 h-2 rounded-full ${c.dot}`} />
          <span className={`text-xs font-bold uppercase tracking-widest ${c.label}`}>
            {asset.ticker || `Asset ${index + 1}`}
          </span>
          {!open && (
            <span className="text-[10px] text-slate-600 font-mono font-normal normal-case tracking-normal ml-1">
              S={asset.spot.toFixed(2)} σ={(asset.vol * 100).toFixed(0)}%
            </span>
          )}
          <span className="text-slate-600 group-hover:text-slate-400 transition-colors ml-auto mr-2">
            {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </span>
        </button>
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={asset.ticker}
            onChange={e => onChange(index, 'ticker', e.target.value.toUpperCase())}
            maxLength={8}
            placeholder="TICKER"
            className="ticker-input w-20 text-center"
            onClick={e => e.stopPropagation()}
          />
          {canRemove && (
            <button
              onClick={() => onRemove(index)}
              className="p-1 rounded-md text-slate-500 hover:text-rose-400 hover:bg-slate-800 transition-colors"
            >
              <X size={14} />
            </button>
          )}
        </div>
      </div>

      {open && (
        <div className="mt-3">
          <Slider
            label="Spot (S/K)"
            value={asset.spot}
            min={0.50} max={1.50} step={0.01}
            fmt={v => v.toFixed(2)}
            onChange={v => onChange(index, 'spot', v)}
            color={c.label}
          />
          <Slider
            label="Vol σ"
            value={asset.vol}
            min={0.05} max={0.80} step={0.01}
            fmt={v => `${(v * 100).toFixed(0)}%`}
            onChange={v => onChange(index, 'vol', v)}
            color={c.label}
          />
          <Slider
            label="Div yield q"
            value={asset.div}
            min={0.00} max={0.05} step={0.002}
            fmt={v => `${(v * 100).toFixed(1)}%`}
            onChange={v => onChange(index, 'div', v)}
            color={c.label}
          />
        </div>
      )}
    </div>
  )
}

export default function InputPanel({ assets, params, onAssetChange, onAddAsset, onRemoveAsset, onParamChange }) {
  const [marketOpen, setMarketOpen]   = useState(true)
  const [summaryOpen, setSummaryOpen] = useState(false)

  return (
    <div className="space-y-3">
      {/* Per-asset cards */}
      {assets.map((asset, i) => (
        <AssetCard
          key={i}
          asset={asset}
          index={i}
          onChange={onAssetChange}
          onRemove={onRemoveAsset}
          canRemove={assets.length > 1}
        />
      ))}

      {/* Add asset button */}
      <button
        onClick={onAddAsset}
        className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl border border-dashed
                   border-slate-700 text-slate-500 hover:border-blue-500 hover:text-blue-400
                   text-xs font-semibold transition-colors"
      >
        <Plus size={14} />
        Add underlying
      </button>

      {/* Market Parameters */}
      <div className="card">
        <button
          onClick={() => setMarketOpen(o => !o)}
          className="w-full flex items-center justify-between group"
        >
          <span className="label">Market Parameters</span>
          <span className="text-slate-600 group-hover:text-slate-400 transition-colors">
            {marketOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </span>
        </button>
        {marketOpen && (
          <div className="mt-3">
            <Slider label="Equicorr ρ" value={params.rho}
              min={0.01} max={0.99} step={0.01} fmt={v => v.toFixed(2)}
              onChange={v => onParamChange('rho', v)} />
            <Slider label="Rate r" value={params.rate}
              min={0.00} max={0.15} step={0.005} fmt={v => `${(v * 100).toFixed(1)}%`}
              onChange={v => onParamChange('rate', v)} />
            <Slider label="TTM" value={params.ttm}
              min={0.25} max={2.00} step={0.25} fmt={v => `${v.toFixed(2)}y`}
              onChange={v => onParamChange('ttm', v)} />
          </div>
        )}
      </div>

      {/* Live Values — collapsed by default */}
      <div className="card">
        <button
          onClick={() => setSummaryOpen(o => !o)}
          className="w-full flex items-center justify-between group"
        >
          <span className="label">Live Values</span>
          <span className="text-slate-600 group-hover:text-slate-400 transition-colors">
            {summaryOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </span>
        </button>
        {summaryOpen && (
          <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
            {assets.map((a, i) => {
              const c = getColor(i)
              return (
                <React.Fragment key={i}>
                  <div className="param-chip">
                    <span className="text-slate-500 text-[10px]">S/K {a.ticker || i+1}</span>
                    <span className={`font-mono font-bold ${c.label}`}>{a.spot.toFixed(2)}</span>
                  </div>
                  <div className="param-chip">
                    <span className="text-slate-500 text-[10px]">σ {a.ticker || i+1}</span>
                    <span className={`font-mono font-bold ${c.label}`}>{(a.vol * 100).toFixed(0)}%</span>
                  </div>
                  <div className="param-chip">
                    <span className="text-slate-500 text-[10px]">q {a.ticker || i+1}</span>
                    <span className={`font-mono font-bold ${c.label}`}>{(a.div * 100).toFixed(1)}%</span>
                  </div>
                </React.Fragment>
              )
            })}
            <div className="param-chip">
              <span className="text-slate-500 text-[10px]">ρ</span>
              <span className="font-mono font-bold text-amber-400">{params.rho.toFixed(2)}</span>
            </div>
            <div className="param-chip">
              <span className="text-slate-500 text-[10px]">r</span>
              <span className="font-mono font-bold text-amber-400">{(params.rate * 100).toFixed(1)}%</span>
            </div>
            <div className="param-chip">
              <span className="text-slate-500 text-[10px]">TTM</span>
              <span className="font-mono font-bold text-amber-400">{params.ttm.toFixed(2)}y</span>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
