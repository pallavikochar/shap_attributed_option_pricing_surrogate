import React from 'react'
import { Zap, Clock, AlertTriangle, Info } from 'lucide-react'

const METHOD_LABEL = {
  analytical: 'Closed-Form',
  binomial:   'CRR Binomial',
  mc:         'Monte Carlo',
  surrogate:  'Neural Network',
}

const METHOD_STYLE = {
  analytical: { gradient: 'from-blue-950/40 to-slate-900',    border: 'border-blue-500/30',   header: 'text-blue-400'   },
  binomial:   { gradient: 'from-violet-950/40 to-slate-900',  border: 'border-violet-500/30', header: 'text-violet-400' },
  mc:         { gradient: 'from-amber-950/30 to-slate-900',   border: 'border-amber-500/30',  header: 'text-amber-400'  },
  surrogate:  { gradient: 'from-blue-950/40 to-slate-900',    border: 'border-blue-500/30',   header: 'text-blue-400'   },
}

function LatencyPill({ ms }) {
  if (ms == null) return null
  const label = ms < 1 ? `${ms.toFixed(3)} ms` : ms < 100 ? `${ms.toFixed(1)} ms` : `${ms.toFixed(0)} ms`
  const fast = ms < 10
  return (
    <span className={`latency-tag ${fast ? 'bg-green-900/60 text-green-400' : 'bg-amber-900/60 text-amber-400'}`}>
      {fast ? <Zap size={10} /> : <Clock size={10} />}
      {label}
    </span>
  )
}

export default function PricePanel({ result, loading, error, method, onRunMC }) {
  const s = METHOD_STYLE[method] ?? METHOD_STYLE.analytical

  const price   = result?.price ?? result?.mc_price ?? result?.surrogate_price
  const latency = result?.latency_ms ?? result?.mc_latency_ms ?? result?.surrogate_latency_ms
  const se      = result?.mc_std_error
  const nPaths  = result?.n_paths
  const methodStr = result?.method

  const isModelNotLoaded = error === 'model_not_loaded'

  return (
    <div className="card space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="label">Result</h3>
        {method === 'mc' && (
          <button
            onClick={onRunMC}
            disabled={loading}
            className="px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-40
                       text-slate-950 text-xs font-bold transition-colors"
          >
            {loading ? 'Pricing…' : 'Run MC'}
          </button>
        )}
      </div>

      <div className={`rounded-2xl border bg-gradient-to-br ${s.gradient} ${s.border} p-5`}>
        <div className="flex items-center justify-between mb-3">
          <span className={`text-xs font-bold uppercase tracking-widest ${s.header}`}>
            {METHOD_LABEL[method] ?? method}
          </span>
          <LatencyPill ms={latency} />
        </div>

        <div className={`price-big ${loading ? 'text-slate-600' : price != null ? 'text-white' : 'text-slate-600'}`}>
          {loading ? '…' : price != null ? price.toFixed(4) : '—'}
        </div>

        <div className="mt-2 min-h-[1.25rem]">
          {isModelNotLoaded ? (
            <div className="flex items-start gap-1.5">
              <Info size={12} className="text-slate-500 mt-0.5 shrink-0" />
              <p className="text-xs text-slate-500 leading-relaxed">
                Run{' '}
                <code className="text-slate-400 bg-slate-800 px-1 rounded text-[10px]">python run_all.py --stage data</code>
                {' '}then{' '}
                <code className="text-slate-400 bg-slate-800 px-1 rounded text-[10px]">--stage train</code>
              </p>
            </div>
          ) : error ? (
            <div className="flex items-center gap-1.5">
              <AlertTriangle size={12} className="text-amber-400 shrink-0" />
              <p className="text-xs text-amber-400">{error}</p>
            </div>
          ) : method === 'mc' && se != null ? (
            <p className="text-xs text-slate-500">
              SE ±{(se * 100).toFixed(3)}%{nPaths ? ` · ${nPaths.toLocaleString()} paths` : ''}
            </p>
          ) : method === 'binomial' && methodStr ? (
            <p className="text-xs text-slate-500">{methodStr}</p>
          ) : method === 'mc' && price == null && !loading ? (
            <p className="text-xs text-slate-600">Click "Run MC" to compute</p>
          ) : null}
        </div>
      </div>
    </div>
  )
}
