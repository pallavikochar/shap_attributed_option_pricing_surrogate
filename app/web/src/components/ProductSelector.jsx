import React from 'react'
import CollapsibleCard from './CollapsibleCard'

const CATEGORIES = [
  {
    name: 'Vanilla',
    color: 'blue',
    products: [
      { id: 'vanilla_call', label: 'Call',     hint: 'BSM · CRR · MC' },
      { id: 'vanilla_put',  label: 'Put',      hint: 'BSM · CRR · MC' },
    ],
  },
  {
    name: 'Digital',
    color: 'violet',
    products: [
      { id: 'digital_call', label: 'Cash Call', hint: 'BSM · CRR · MC' },
      { id: 'digital_put',  label: 'Cash Put',  hint: 'BSM · CRR · MC' },
    ],
  },
  {
    name: 'Barrier',
    color: 'orange',
    products: [
      { id: 'barrier_down_in_call',  label: 'Down-In Call',  hint: 'MC' },
      { id: 'barrier_down_out_call', label: 'Down-Out Call', hint: 'MC' },
      { id: 'barrier_up_in_call',    label: 'Up-In Call',    hint: 'MC' },
      { id: 'barrier_up_out_call',   label: 'Up-Out Call',   hint: 'MC' },
      { id: 'barrier_down_in_put',   label: 'Down-In Put',   hint: 'MC' },
      { id: 'barrier_down_out_put',  label: 'Down-Out Put',  hint: 'MC' },
    ],
  },
  {
    name: 'Multi-Asset',
    color: 'emerald',
    products: [
      { id: 'exchange_option',    label: 'Exchange',      hint: 'Margrabe · MC', multi: true },
      { id: 'geometric_avg_call', label: 'Geo-Avg Call',  hint: 'Closed-form · MC', multi: true },
      { id: 'geometric_avg_put',  label: 'Geo-Avg Put',   hint: 'Closed-form · MC', multi: true },
    ],
  },
  {
    name: 'FX / Quanto',
    color: 'teal',
    products: [
      { id: 'fx_call',     label: 'FX Call',     hint: 'GK · MC' },
      { id: 'fx_put',      label: 'FX Put',      hint: 'GK · MC' },
      { id: 'quanto_call', label: 'Quanto Call', hint: 'BSM adj · MC' },
      { id: 'quanto_put',  label: 'Quanto Put',  hint: 'BSM adj · MC' },
    ],
  },
  {
    name: 'Path-Dependent',
    color: 'pink',
    products: [
      { id: 'asian_avg_call',      label: 'Asian Call',    hint: 'MC' },
      { id: 'asian_avg_put',       label: 'Asian Put',     hint: 'MC' },
      { id: 'callable_yield_note', label: 'Callable Note', hint: 'MC' },
    ],
  },
  {
    name: 'Structured',
    color: 'amber',
    products: [
      { id: 'worst_of_autocall',          label: 'Worst-of Autocall',    hint: 'NN Surrogate · MC',  multi: true },
      { id: 'dual_directional_buffered',  label: 'Dual Directional',     hint: 'Static Replication' },
      { id: 'trigger_jump_worst_of',      label: 'Trigger Jump',         hint: 'MC · worst-of + digital', multi: true },
    ],
  },
]

const CC = {
  blue:    { cat: 'text-blue-400',    sel: 'border-blue-500 bg-blue-500/15 text-blue-200',    base: 'border-slate-700 bg-slate-800/50 text-slate-400 hover:border-blue-600/50 hover:text-blue-300' },
  violet:  { cat: 'text-violet-400',  sel: 'border-violet-500 bg-violet-500/15 text-violet-200',  base: 'border-slate-700 bg-slate-800/50 text-slate-400 hover:border-violet-600/50 hover:text-violet-300' },
  orange:  { cat: 'text-orange-400',  sel: 'border-orange-500 bg-orange-500/15 text-orange-200',  base: 'border-slate-700 bg-slate-800/50 text-slate-400 hover:border-orange-600/50 hover:text-orange-300' },
  emerald: { cat: 'text-emerald-400', sel: 'border-emerald-500 bg-emerald-500/15 text-emerald-200', base: 'border-slate-700 bg-slate-800/50 text-slate-400 hover:border-emerald-600/50 hover:text-emerald-300' },
  teal:    { cat: 'text-teal-400',    sel: 'border-teal-500 bg-teal-500/15 text-teal-200',    base: 'border-slate-700 bg-slate-800/50 text-slate-400 hover:border-teal-600/50 hover:text-teal-300' },
  pink:    { cat: 'text-pink-400',    sel: 'border-pink-500 bg-pink-500/15 text-pink-200',    base: 'border-slate-700 bg-slate-800/50 text-slate-400 hover:border-pink-600/50 hover:text-pink-300' },
  amber:   { cat: 'text-amber-400',   sel: 'border-amber-500 bg-amber-500/20 text-amber-200 shadow-amber-500/10 shadow-md', base: 'border-slate-700 bg-slate-800/50 text-slate-400 hover:border-amber-600/50 hover:text-amber-300' },
}

export default function ProductSelector({ selected, onChange }) {
  return (
    <CollapsibleCard title="Product Type">
      <div className="space-y-3">
        {CATEGORIES.map(cat => {
          const cc = CC[cat.color]
          return (
            <div key={cat.name}>
              <p className={`text-[10px] font-bold uppercase tracking-widest mb-1.5 ${cc.cat}`}>
                {cat.name}
              </p>
              <div className="flex flex-wrap gap-1.5">
                {cat.products.map(p => {
                  const isSel = selected === p.id
                  return (
                    <button
                      key={p.id}
                      onClick={() => onChange(p.id)}
                      title={p.hint}
                      className={`px-2.5 py-1 rounded-lg border text-xs font-medium transition-all ${isSel ? cc.sel : cc.base}`}
                    >
                      {p.label}
                      {p.multi && <span className="ml-1 text-[9px] opacity-50">2A+</span>}
                    </button>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
    </CollapsibleCard>
  )
}
