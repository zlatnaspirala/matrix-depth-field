interface PanoramaRingOverlayProps {
  mode: 'room' | 'object';
  sectors: boolean[];
  currentSector: number;
  coveredCount: number;
  completed: boolean;
}

export function PanoramaRingOverlay({
  mode,
  sectors,
  currentSector,
  coveredCount,
  completed,
}: PanoramaRingOverlayProps) {
  const total = sectors.length;
  const pct = Math.round((coveredCount / total) * 100);
  const cx = 44;
  const cy = 44;
  const r = 32;

  const title = completed
    ? mode === 'object'
      ? '360° Object Complete'
      : '360° Room Complete'
    : mode === 'object'
    ? '360° Around Object'
    : '360° Room Scan';

  const hint = completed
    ? mode === 'object'
      ? 'Use Object 360° view & drag to inspect'
      : 'Use Inside 360° view to look around'
    : mode === 'object'
    ? 'Walk slowly around the object keeping it centered'
    : 'Turn slowly in a full circle';

  return (
    <div className="pointer-events-none fixed top-16 left-1/2 z-20 flex -translate-x-1/2 items-center gap-3 rounded-xl border border-white/10 bg-[#0b0f17]/90 px-3.5 py-2 shadow-xl">
      <svg width="88" height="88" viewBox="0 0 88 88" className="h-12 w-12 shrink-0">
        {sectors.map((filled, idx) => {
          const a0 = (idx / total) * Math.PI * 2 - Math.PI / 2;
          const a1 = ((idx + 0.82) / total) * Math.PI * 2 - Math.PI / 2;
          const x0 = cx + Math.cos(a0) * r;
          const y0 = cy + Math.sin(a0) * r;
          const x1 = cx + Math.cos(a1) * r;
          const y1 = cy + Math.sin(a1) * r;
          const isCurrent = idx === currentSector;

          return (
            <path
              key={idx}
              d={`M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`}
              fill="none"
              stroke={
                isCurrent
                  ? '#f59e0b'
                  : filled
                  ? mode === 'object'
                    ? '#34d399'
                    : '#22d3ee'
                  : 'rgba(148, 163, 184, 0.25)'
              }
              strokeWidth={isCurrent ? 7 : 5}
              strokeLinecap="round"
            />
          );
        })}
        <text
          x={cx}
          y={cy + 4}
          textAnchor="middle"
          className="fill-slate-100 text-[13px] font-semibold font-mono-tabular"
        >
          {pct}%
        </text>
      </svg>

      <div className="flex flex-col">
        <span className="text-xs font-semibold text-slate-100 whitespace-nowrap">
          {title}
        </span>
        <span className="text-[11px] text-slate-400 font-mono-tabular whitespace-nowrap">
          {coveredCount}/{total} sectors captured
        </span>
        <span className="text-[11px] text-cyan-300/90 whitespace-nowrap">
          {hint}
        </span>
      </div>
    </div>
  );
}
