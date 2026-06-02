import React, { useState } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'

export default function CollapsibleCard({ title, defaultOpen = true, badge, children, className = '' }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className={`card ${className}`}>
      <button
        onClick={() => setOpen(o => !o)}
        className="w-full flex items-center justify-between group"
      >
        <span className="label flex items-center gap-2">
          {title}
          {badge && <span className="text-[10px] text-slate-600 font-normal normal-case tracking-normal">{badge}</span>}
        </span>
        <span className="text-slate-600 group-hover:text-slate-400 transition-colors shrink-0">
          {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        </span>
      </button>
      {open && <div className="mt-3">{children}</div>}
    </div>
  )
}
