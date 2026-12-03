/**
 * Optional synthetic 3D calibration studio feed used ONLY when a physical webcam
 * is unavailable or denied and the user explicitly chooses to test the spatial
 * reconstruction pipeline with a calibration rig.
 */
export class CalibrationFeedGenerator {
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private phase = 0;

  constructor(width = 480, height = 360) {
    this.canvas = document.createElement('canvas');
    this.canvas.width = width;
    this.canvas.height = height;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Could not create calibration canvas context');
    }
    this.ctx = ctx;
  }

  renderFrame(deltaSec: number): HTMLCanvasElement {
    this.phase += deltaSec * 0.65;
    const { width: w, height: h } = this.canvas;
    const ctx = this.ctx;

    // Studio backdrop gradient
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, '#121826');
    bg.addColorStop(0.52, '#1d2738');
    bg.addColorStop(1, '#2d3748');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle pan offset simulating handheld webcam sweep
    const panX = Math.sin(this.phase) * 34;
    const panY = Math.cos(this.phase * 0.7) * 10;

    // Perspective grid floor
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
    ctx.lineWidth = 1;
    const horizonY = h * 0.52 + panY * 0.3;
    for (let i = -8; i <= 8; i++) {
      ctx.beginPath();
      ctx.moveTo(w * 0.5 + panX * 0.4 + i * 26, horizonY);
      ctx.lineTo(w * 0.5 + panX * 1.4 + i * 110, h);
      ctx.stroke();
    }
    for (let r = 1; r <= 7; r++) {
      const t = r / 7;
      const y = horizonY + t * t * (h - horizonY);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Background architectural monoliths (slower parallax)
    const drawBlock = (
      cx: number,
      cy: number,
      bw: number,
      bh: number,
      parallax: number,
      topColor: string,
      sideColor: string,
      frontColor: string
    ) => {
      const x = cx + panX * parallax;
      const y = cy + panY * parallax;
      const dx = (w * 0.5 - x) * 0.12;
      const dy = -bh * 0.16;

      ctx.fillStyle = frontColor;
      ctx.fillRect(x - bw / 2, y - bh / 2, bw, bh);

      // Top face
      ctx.fillStyle = topColor;
      ctx.beginPath();
      ctx.moveTo(x - bw / 2, y - bh / 2);
      ctx.lineTo(x + bw / 2, y - bh / 2);
      ctx.lineTo(x + bw / 2 + dx, y - bh / 2 + dy);
      ctx.lineTo(x - bw / 2 + dx, y - bh / 2 + dy);
      ctx.closePath();
      ctx.fill();

      // Side face
      ctx.fillStyle = sideColor;
      ctx.beginPath();
      if (dx >= 0) {
        ctx.moveTo(x + bw / 2, y - bh / 2);
        ctx.lineTo(x + bw / 2, y + bh / 2);
        ctx.lineTo(x + bw / 2 + dx, y + bh / 2 + dy);
        ctx.lineTo(x + bw / 2 + dx, y - bh / 2 + dy);
      } else {
        ctx.moveTo(x - bw / 2, y - bh / 2);
        ctx.lineTo(x - bw / 2, y + bh / 2);
        ctx.lineTo(x - bw / 2 + dx, y + bh / 2 + dy);
        ctx.lineTo(x - bw / 2 + dx, y - bh / 2 + dy);
      }
      ctx.closePath();
      ctx.fill();
    };

    drawBlock(w * 0.24, h * 0.48, 72, 118, 0.55, '#64748b', '#334155', '#475569');
    drawBlock(w * 0.77, h * 0.45, 68, 134, 0.5, '#94a3b8', '#475569', '#64748b');

    // Foreground sculpted calibration sphere & pedestal (high parallax)
    const fx = w * 0.5 + panX * 1.15;
    const fy = h * 0.61 + panY * 1.1;

    // Pedestal
    drawBlock(w * 0.5, h * 0.74, 96, 62, 1.15, '#cbd5e1', '#475569', '#94a3b8');

    // Shaded foreground sphere
    const grad = ctx.createRadialGradient(fx - 16, fy - 18, 6, fx, fy, 46);
    grad.addColorStop(0, '#f8fafc');
    grad.addColorStop(0.45, '#38bdf8');
    grad.addColorStop(0.85, '#0369a1');
    grad.addColorStop(1, '#0c4a6e');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(fx, fy, 46, 0, Math.PI * 2);
    ctx.fill();

    // High-contrast calibration target rings on sphere for crisp optical flow tracking
    ctx.strokeStyle = 'rgba(255,255,255,0.65)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(fx, fy, 42, 14, 0.25, 0, Math.PI * 2);
    ctx.stroke();

    return this.canvas;
  }
}
