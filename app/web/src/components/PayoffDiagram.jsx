import React, { useMemo } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ReferenceLine, ResponsiveContainer, Label,
} from 'recharts'

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs shadow-xl">
      <p className="text-slate-400 mb-1">S/S₀ = {label}</p>
      {payload.map(p => (
        <p key={p.name} style={{ color: p.color }} className="font-mono">
          {p.name}: ${p.value?.toFixed(2)}
        </p>
      ))}
    </div>
  )
}

export default function PayoffDiagram({ result }) {
  const data = useMemo(() => {
    if (!result?.payoff_xs) return []
    return result.payoff_xs.map((x, i) => ({
      x: x.toFixed(3),
      note:  result.payoff_note[i],
      index: result.payoff_index[i],
    }))
  }, [result])

  if (!result) return null

  const { B, C, notional } = (() => {
    const p = result.params ?? {}
    return {
      B: p.B ?? 0.90,
      C: p.C ?? 1.1225,
      notional: result.components?.[0] ? undefined : undefined,
    }
  })()

  // Notional from issue_price
  const N = result.issue_price ?? 1000

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <h3 className="label">Payoff at Maturity</h3>
        <div className="flex items-center gap-4 text-[10px] text-slate-500">
          <span className="flex items-center gap-1.5">
            <span className="w-5 h-0.5 bg-amber-400 inline-block" />
            Note
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-5 h-0.5 bg-slate-500 inline-block border-dashed" />
            Index
          </span>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={280}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis
            dataKey="x"
            ticks={[0.5, 0.7, 0.85, 0.9, 1.0, 1.1225, 1.3, 1.5, 1.7].map(v => v.toFixed(3))}
            tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'monospace' }}
            tickLine={false}
          >
            <Label value="S_T / S₀" position="insideBottom" offset={-12}
              fill="#475569" fontSize={10} />
          </XAxis>
          <YAxis
            tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'monospace' }}
            tickLine={false}
            tickFormatter={v => `$${v}`}
            width={56}
          />
          <Tooltip content={<CustomTooltip />} />

          {/* Buffer level */}
          <ReferenceLine x={B.toFixed(3)} stroke="#f59e0b" strokeDasharray="4 4" strokeOpacity={0.5}>
            <Label value={`B=${B}`} position="insideTopRight" fill="#f59e0b" fontSize={9} />
          </ReferenceLine>
          {/* ATM */}
          <ReferenceLine x="1.000" stroke="#6366f1" strokeDasharray="4 4" strokeOpacity={0.4}>
            <Label value="ATM" position="insideTopRight" fill="#6366f1" fontSize={9} />
          </ReferenceLine>
          {/* Cap */}
          <ReferenceLine x={C.toFixed(3)} stroke="#10b981" strokeDasharray="4 4" strokeOpacity={0.5}>
            <Label value={`Cap=${C}`} position="insideTopLeft" fill="#10b981" fontSize={9} />
          </ReferenceLine>

          <Line
            type="monotone" dataKey="note" name="Note" dot={false}
            stroke="#f59e0b" strokeWidth={2.5} activeDot={{ r: 4 }}
          />
          <Line
            type="monotone" dataKey="index" name="Index" dot={false}
            stroke="#475569" strokeWidth={1.5} strokeDasharray="5 5"
          />
        </LineChart>
      </ResponsiveContainer>

      {/* Key levels summary */}
      <div className="mt-3 grid grid-cols-4 gap-2">
        {[
          { label: 'Buffer',        val: `${(((result.params?.B != null ? 1 - result.params.B : 0.10)) * 100).toFixed(0)}%`,  sub: `B = ${result.params?.B?.toFixed(2) ?? '—'}` },
          { label: 'Min Payment',   val: `${((result.params?.M ?? 0.10) * 100).toFixed(0)}%`,      sub: `floor` },
          { label: 'Cap Level',     val: result.params?.C?.toFixed(4) ?? '—',                      sub: 'max return' },
          { label: 'Participation', val: `${((result.params?.part ?? 1) * 100).toFixed(0)}%`,      sub: 'upside' },
        ].map(item => (
          <div key={item.label} className="rounded-lg bg-slate-800/50 border border-slate-700/50 px-2.5 py-2 text-center">
            <p className="text-[10px] text-slate-500">{item.label}</p>
            <p className="text-sm font-bold text-amber-400 font-mono mt-0.5">{item.val}</p>
            <p className="text-[10px] text-slate-600 mt-0.5">{item.sub}</p>
          </div>
        ))}
      </div>
    </div>
  )
}
