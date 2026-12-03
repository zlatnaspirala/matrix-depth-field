import { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, Layers, Activity, ScanLine } from 'lucide-react';
import type { DepthFrame } from '../types/scanner';

interface ViewfinderOverlayProps {
  frame: DepthFrame | null;
  active: boolean;
}

export function ViewfinderOverlay({ frame, active }: ViewfinderOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const [viewMode, setViewMode] = useState<'contours' | 'flow' | 'depth'>('contours');

  useEffect(() => {
    if (!frame || collapsed || !active) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width: w, height: h, rgba, depth, features, contourMask } = frame;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const imgData = ctx.createImageData(w, h);
    if (viewMode === 'contours') {
      const dst = imgData.data;
      for (let i = 0; i < contourMask.length; i++) {
        const i4 = i * 4;
        const c = contourMask[i];
        if (c === 2) {
          // Corner intersection in amber
          dst[i4] = 245;
          dst[i4 + 1] = 158;
          dst[i4 + 2] = 11;
          dst[i4 + 3] = 255;
        } else if (c === 1) {
          // Structural room edge in cyan
          dst[i4] = 34;
          dst[i4 + 1] = 211;
          dst[i4 + 2] = 238;
          dst[i4 + 3] = 255;
        } else {
          // Dimmed source frame behind room contours
          dst[i4] = Math.round(rgba[i4] * 0.36);
          dst[i4 + 1] = Math.round(rgba[i4 + 1] * 0.36);
          dst[i4 + 2] = Math.round(rgba[i4 + 2] * 0.36);
          dst[i4 + 3] = 255;
        }
      }
      ctx.putImageData(imgData, 0, 0);
    } else if (viewMode === 'flow') {
      imgData.data.set(rgba);
      ctx.putImageData(imgData, 0, 0);

      // Render tracked optical flow keypoints and parallax vectors
      ctx.lineWidth = 1.25;
      for (let i = 0; i < features.length; i++) {
        const f = features[i];
        const px = f.x * w;
        const py = f.y * h;
        const mag = Math.hypot(f.dx, f.dy);

        ctx.fillStyle = mag > 1.2 ? '#22d3ee' : 'rgba(226, 232, 240, 0.72)';
        ctx.fillRect(px - 1, py - 1, 2.2, 2.2);

        if (mag > 0.35) {
          ctx.strokeStyle = '#38bdf8';
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(px + f.dx * 3.5, py + f.dy * 3.5);
          ctx.stroke();
        }
      }
    } else {
      // Render live depth heatmap preview
      const dst = imgData.data;
      for (let i = 0; i < depth.length; i++) {
        const t = Math.max(0, Math.min(1, depth[i]));
        let r = 0;
        let g = 0;
        let b = 0;
        if (t < 0.33) {
          const k = t / 0.33;
          r = 20 + 13 * k;
          g = 90 + 122 * k;
          b = 184 + 58 * k;
        } else if (t < 0.66) {
          const k = (t - 0.33) / 0.33;
          r = 33 + 184 * k;
          g = 212 - 12 * k;
          b = 242 - 158 * k;
        } else {
          const k = (t - 0.66) / 0.34;
          r = 217 + 33 * k;
          g = 200 - 112 * k;
          b = 84 - 38 * k;
        }
        const i4 = i * 4;
        dst[i4] = r;
        dst[i4 + 1] = g;
        dst[i4 + 2] = b;
        dst[i4 + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
    }
  }, [frame, collapsed, active, viewMode]);

  if (!active) return null;

  return (
    <div className="fixed top-4 right-4 z-20 flex flex-col items-end gap-2">
      <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-[#0b0f17]/90 px-2 py-1.5 shadow-lg">
        {!collapsed && (
          <>
            <button
              type="button"
              onClick={() => setViewMode('contours')}
              className={`flex items-center gap-1 rounded px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'contours'
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <ScanLine className="h-3.5 w-3.5" />
              <span>Contours</span>
            </button>
            <button
              type="button"
              onClick={() => setViewMode('flow')}
              className={`flex items-center gap-1 rounded px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'flow'
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              <span>Flow</span>
            </button>
            <button
              type="button"
              onClick={() => setViewMode('depth')}
              className={`flex items-center gap-1 rounded px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'depth'
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              <span>Depth</span>
            </button>
          </>
        )}
        <button
          type="button"
          onClick={() => setCollapsed((c) => !c)}
          aria-label={collapsed ? 'Show camera feed' : 'Hide camera feed'}
          className="flex items-center gap-1 rounded px-2 py-1 text-xs font-medium text-slate-300 hover:bg-white/5 whitespace-nowrap shrink-0"
        >
          {collapsed ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
          <span>{collapsed ? 'Show Feed' : 'Hide'}</span>
        </button>
      </div>

      {!collapsed && (
        <div className="overflow-hidden rounded-lg border border-white/10 bg-[#0b0f17] shadow-xl">
          <canvas
            ref={canvasRef}
            className="block h-[156px] w-[208px] object-cover"
          />
          <div className="flex items-center justify-between border-t border-white/10 px-2.5 py-1.5 text-[11px] text-slate-400 font-mono-tabular">
            <span>
              {viewMode === 'contours'
                ? 'Room Edges'
                : viewMode === 'flow'
                ? 'LK Flow'
                : 'Near / Far'}
            </span>
            <span>
              {frame
                ? viewMode === 'contours'
                  ? `${frame.contourCount} edges`
                  : `${frame.features.length} pts`
                : '0 pts'}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
