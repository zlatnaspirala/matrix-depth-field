import type {
  CameraIntrinsics,
  CameraPose,
  DepthFrame,
  FrameSnapshot,
  GyroReading,
  ScanConfig,
  TrackedFeature,
} from '../types/scanner';
import { createCameraIntrinsics } from './multiViewAligner';

/**
 * Neural-MVS Optical Flow & Snapshot Synchronization Engine:
 * 1. Exact pinhole camera kinematics matching 3D unprojection (fx = fy = h / (2*tan(fov/2)))
 * 2. Coarse-to-fine Lucas-Kanade optical flow with MAD outlier rejection
 * 3. Temporal Frame Snapshot Ring Buffer so async Depth Anything V2 predictions
 *    pair 1:1 with the exact RGBA image and CameraPose that produced them
 * 4. Flow-warped disparity propagation for smooth 30fps preview between AI inferences
 * 5. Geometric CV fallback producing calibrated disparity when AI is disabled/loading
 */
export class SpatialVisionEngine {
  readonly width: number;
  readonly height: number;
  readonly intrinsics: CameraIntrinsics;

  private prevLuma: Float32Array;
  private currLuma: Float32Array;
  private smoothLuma: Float32Array;
  private halfPrevLuma: Float32Array;
  private halfCurrLuma: Float32Array;
  private currRgba: Uint8ClampedArray;

  private gradX: Float32Array;
  private gradY: Float32Array;
  private gradMag: Float32Array;
  private sharpnessMap: Float32Array;
  private smoothSharpness: Float32Array;
  private parallaxDepth: Float32Array;
  private rawDepth: Float32Array;
  private smoothedDepth: Float32Array;
  private tempDepth: Float32Array;
  private liveDisparity: Float32Array;
  private warpedDisparity: Float32Array;
  private confidence: Float32Array;
  private contourMask: Uint8Array;

  private ceilingSeamRow: Float32Array;
  private floorSeamRow: Float32Array;
  private colCornerScore: Float32Array;

  private neuralDisparity: Float32Array;
  private neuralDisparityMin = 0;
  private neuralDisparityMax = 1;
  private hasNeuralDepth = false;
  private neuralDepthUpdatedAt = 0;
  private neuralPoseAtCapture: CameraPose = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };

  private frameSeq = 0;
  private lastProcessTime = 0;
  private snapshotRing: FrameSnapshot[] = [];
  private pinnedNeuralSnapshots = new Map<number, FrameSnapshot>();
  private readonly maxSnapshots = 48;

  private hasPrevFrame = false;
  private pose: CameraPose = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
  private poseBias: CameraPose = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
  private lastKeyframePose: CameraPose = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };

  private offscreenCanvas: HTMLCanvasElement;
  private offscreenCtx: CanvasRenderingContext2D;
  private inferCanvas: HTMLCanvasElement;
  private inferCtx: CanvasRenderingContext2D;

  constructor(width = 320, height = 240) {
    this.width = width;
    this.height = height;
    this.intrinsics = createCameraIntrinsics(width, height, 54);

    const len = width * height;
    const halfLen = (width >> 1) * (height >> 1);

    this.prevLuma = new Float32Array(len);
    this.currLuma = new Float32Array(len);
    this.smoothLuma = new Float32Array(len);
    this.halfPrevLuma = new Float32Array(halfLen);
    this.halfCurrLuma = new Float32Array(halfLen);
    this.currRgba = new Uint8ClampedArray(len * 4);

    this.gradX = new Float32Array(len);
    this.gradY = new Float32Array(len);
    this.gradMag = new Float32Array(len);
    this.sharpnessMap = new Float32Array(len);
    this.smoothSharpness = new Float32Array(len);
    this.parallaxDepth = new Float32Array(len);
    this.rawDepth = new Float32Array(len);
    this.smoothedDepth = new Float32Array(len);
    this.tempDepth = new Float32Array(len);
    this.liveDisparity = new Float32Array(len);
    this.warpedDisparity = new Float32Array(len);
    this.confidence = new Float32Array(len);
    this.contourMask = new Uint8Array(len);

    this.ceilingSeamRow = new Float32Array(width);
    this.floorSeamRow = new Float32Array(width);
    this.colCornerScore = new Float32Array(width);
    this.neuralDisparity = new Float32Array(len);

    this.offscreenCanvas = document.createElement('canvas');
    this.offscreenCanvas.width = width;
    this.offscreenCanvas.height = height;
    const ctx = this.offscreenCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not initialize 2D analysis context');
    }
    this.offscreenCtx = ctx;
    this.inferCanvas = document.createElement('canvas');
    this.inferCanvas.width = 224;
    this.inferCanvas.height = 168;
    const iCtx = this.inferCanvas.getContext('2d', { willReadFrequently: true });
    if (!iCtx) {
      throw new Error('Could not initialize inference resize context');
    }
    this.inferCtx = iCtx;
    this.parallaxDepth.fill(0.45);
  }

  resetTracking(): void {
    this.hasPrevFrame = false;
    this.hasNeuralDepth = false;
    this.lastProcessTime = 0;
    this.snapshotRing = [];
    this.pinnedNeuralSnapshots.clear();
    this.pose = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
    this.poseBias = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
    this.lastKeyframePose = { ...this.pose };
    this.parallaxDepth.fill(0.45);
    this.smoothedDepth.fill(0.45);
  }

  /**
   * Applies ONLY the ICP/ORB residual delta (corrected - snapshotPose) to the current live pose,
   * preventing async worker latency from pulling live orientation backwards in time.
   */
  applyAlignedPoseCorrection(
    snapshotPose: CameraPose,
    corrected: CameraPose,
    gyroUsed = false
  ): void {
    const dx = Math.max(-0.45, Math.min(0.45, corrected.x - snapshotPose.x));
    const dy = Math.max(-0.35, Math.min(0.35, corrected.y - snapshotPose.y));
    const dz = Math.max(-0.45, Math.min(0.45, corrected.z - snapshotPose.z));
    let rawDYaw = corrected.yaw - snapshotPose.yaw;
    while (rawDYaw > Math.PI) rawDYaw -= Math.PI * 2;
    while (rawDYaw < -Math.PI) rawDYaw += Math.PI * 2;
    const dYaw = Math.max(-0.65, Math.min(0.65, rawDYaw));
    const dPitch = Math.max(-0.35, Math.min(0.35, corrected.pitch - snapshotPose.pitch));
    const dRoll = Math.max(-0.2, Math.min(0.2, corrected.roll - snapshotPose.roll));

    this.pose.x += dx * 0.75;
    this.pose.y += dy * 0.75;
    this.pose.z += dz * 0.75;
    this.pose.yaw += dYaw * 0.8;
    this.pose.pitch = Math.max(-1.1, Math.min(1.1, this.pose.pitch + dPitch * 0.72));
    this.pose.roll = Math.max(-0.55, Math.min(0.55, this.pose.roll + dRoll * 0.6));

    if (gyroUsed) {
      // Persist rotational bias only when hardware gyro supplies absolute angles
      this.poseBias.yaw = Math.max(-0.65, Math.min(0.65, this.poseBias.yaw + dYaw * 0.5));
      this.poseBias.pitch = Math.max(-0.35, Math.min(0.35, this.poseBias.pitch + dPitch * 0.4));
      this.poseBias.roll = Math.max(-0.2, Math.min(0.2, this.poseBias.roll + dRoll * 0.35));
    }
  }

  markKeyframeCaptured(poseOverride?: CameraPose): void {
    this.lastKeyframePose = poseOverride ? { ...poseOverride } : { ...this.pose };
  }

  getPose(): CameraPose {
    return { ...this.pose };
  }

  /**
   * Pairs an asynchronous Depth Anything V2 raw disparity tensor with its exact captured
   * FrameSnapshot (matching frameId), resampling to engine dimensions cleanly.
   */
  resolveNeuralDisparity(
    frameId: number,
    rawDisp: Float32Array,
    srcW: number,
    srcH: number
  ): { snapshot: FrameSnapshot | null; disparity: Float32Array } {
    const w = this.width;
    const h = this.height;
    const resampled = new Float32Array(w * h);

    if (srcW === w && srcH === h && rawDisp.length === w * h) {
      resampled.set(rawDisp);
    } else {
      for (let y = 0; y < h; y++) {
        const sy = (y / Math.max(1, h - 1)) * (srcH - 1);
        const y0 = Math.floor(sy);
        const y1 = Math.min(srcH - 1, y0 + 1);
        const fy = sy - y0;
        for (let x = 0; x < w; x++) {
          const sx = (x / Math.max(1, w - 1)) * (srcW - 1);
          const x0 = Math.floor(sx);
          const x1 = Math.min(srcW - 1, x0 + 1);
          const fx = sx - x0;

          const d00 = rawDisp[y0 * srcW + x0];
          const d10 = rawDisp[y0 * srcW + x1];
          const d01 = rawDisp[y1 * srcW + x0];
          const d11 = rawDisp[y1 * srcW + x1];
          const top = d00 + (d10 - d00) * fx;
          const bot = d01 + (d11 - d01) * fx;
          resampled[y * w + x] = top + (bot - top) * fy;
        }
      }
    }

    // Track robust bounds for viewfinder visualization while keeping raw disparity untouched
    let minD = Infinity;
    let maxD = -Infinity;
    for (let i = 0; i < resampled.length; i += 2) {
      const v = resampled[i];
      if (v < minD) minD = v;
      if (v > maxD) maxD = v;
    }

    const snapshot =
      this.pinnedNeuralSnapshots.get(frameId) ??
      this.snapshotRing.find((s) => s.frameId === frameId) ??
      null;
    this.pinnedNeuralSnapshots.delete(frameId);

    this.neuralDisparity.set(resampled);
    this.neuralDisparityMin = Number.isFinite(minD) ? minD : 0;
    this.neuralDisparityMax = Number.isFinite(maxD) ? maxD : 1;
    this.hasNeuralDepth = true;
    this.neuralDepthUpdatedAt = performance.now();
    if (snapshot) {
      this.neuralPoseAtCapture = { ...snapshot.pose };
    } else {
      this.neuralPoseAtCapture = { ...this.pose };
    }

    return { snapshot, disparity: resampled };
  }

  prepareInferenceFrame(outW = 224, outH = 168): {
    frameId: number;
    rgbaBuffer: ArrayBuffer;
    width: number;
    height: number;
  } | null {
    const latest = this.snapshotRing[this.snapshotRing.length - 1];
    if (!latest) return null;

    // Pin dispatched snapshot so high inference latency never loses its pose/RGBA match
    this.pinnedNeuralSnapshots.set(latest.frameId, latest);
    if (this.pinnedNeuralSnapshots.size > 16) {
      const oldestKey = this.pinnedNeuralSnapshots.keys().next().value;
      if (oldestKey !== undefined) this.pinnedNeuralSnapshots.delete(oldestKey);
    }

    // Resample cleanly onto exact 4:3 ViT patch-14 compatible grid (224x168 = 16x12 patches)
    if (this.inferCanvas.width !== outW || this.inferCanvas.height !== outH) {
      this.inferCanvas.width = outW;
      this.inferCanvas.height = outH;
    }
    this.inferCtx.drawImage(this.offscreenCanvas, 0, 0, outW, outH);
    const scaled = this.inferCtx.getImageData(0, 0, outW, outH).data;
    const copy = new Uint8ClampedArray(scaled);

    return {
      frameId: latest.frameId,
      rgbaBuffer: copy.buffer,
      width: outW,
      height: outH,
    };
  }

  processVideoFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    config: ScanConfig,
    gyro?: GyroReading
  ): DepthFrame | null {
    const w = this.width;
    const h = this.height;

    if (source instanceof HTMLVideoElement) {
      if (source.readyState < 2 || source.videoWidth === 0) return null;
    }

    const nowMs = performance.now();
    const dtSec =
      this.lastProcessTime > 0
        ? Math.max(0.015, Math.min(0.25, (nowMs - this.lastProcessTime) / 1000))
        : 0.04;
    this.lastProcessTime = nowMs;

    this.frameSeq++;
    const frameId = this.frameSeq;

    // Aspect-preserving center crop so 16:9 / portrait feeds map 1:1 to square 4:3 intrinsics
    const srcW = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
    const srcH = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
    const srcAspect = srcW / Math.max(1, srcH);
    const dstAspect = w / Math.max(1, h);
    let sx = 0;
    let sy = 0;
    let sw = srcW;
    let sh = srcH;
    if (Math.abs(srcAspect - dstAspect) > 0.015) {
      if (srcAspect > dstAspect) {
        sw = srcH * dstAspect;
        sx = (srcW - sw) * 0.5;
      } else {
        sh = srcW / dstAspect;
        sy = (srcH - sh) * 0.5;
      }
    }

    this.offscreenCtx.save();
    if (config.mirrorWebcam) {
      this.offscreenCtx.translate(w, 0);
      this.offscreenCtx.scale(-1, 1);
    }
    this.offscreenCtx.drawImage(source, sx, sy, sw, sh, 0, 0, w, h);
    this.offscreenCtx.restore();

    const imageData = this.offscreenCtx.getImageData(0, 0, w, h);
    const rgba = imageData.data;
    this.currRgba.set(rgba);

    // 1. Luminance extraction
    for (let i = 0, p = 0; i < rgba.length; i += 4, p++) {
      this.currLuma[p] =
        (0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]) / 255;
    }

    // Half-resolution pyramid for coarse optical flow
    const hw = w >> 1;
    const hh = h >> 1;
    for (let y = 0; y < hh; y++) {
      const y2 = y * 2;
      for (let x = 0; x < hw; x++) {
        const x2 = x * 2;
        const idx = y2 * w + x2;
        this.halfCurrLuma[y * hw + x] =
          0.25 *
          (this.currLuma[idx] +
            this.currLuma[idx + 1] +
            this.currLuma[idx + w] +
            this.currLuma[idx + w + 1]);
      }
    }

    // 2. 3x3 Gaussian-denoised luminance -> crisp gradients free of dim-wall sensor grain
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const idx = row + x;
        this.smoothLuma[idx] =
          (this.currLuma[idx] * 4 +
            this.currLuma[idx - 1] * 2 +
            this.currLuma[idx + 1] * 2 +
            this.currLuma[idx - w] * 2 +
            this.currLuma[idx + w] * 2 +
            this.currLuma[idx - w - 1] +
            this.currLuma[idx - w + 1] +
            this.currLuma[idx + w - 1] +
            this.currLuma[idx + w + 1]) /
          16;
      }
    }

    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const idx = row + x;
        const gx = 0.5 * (this.smoothLuma[idx + 1] - this.smoothLuma[idx - 1]);
        const gy = 0.5 * (this.smoothLuma[idx + w] - this.smoothLuma[idx - w]);
        const mag = Math.hypot(gx, gy);
        this.gradX[idx] = gx;
        this.gradY[idx] = gy;
        this.gradMag[idx] = mag;
        this.sharpnessMap[idx] = Math.min(1, mag * 2.4);
      }
    }

    this.boxSmoothMap(this.sharpnessMap, this.smoothSharpness, w, h, 3);

    // 3. Grid-based Shi-Tomasi corner selection + Coarse-to-Fine Lucas-Kanade Optical Flow
    const features: TrackedFeature[] = [];
    let parallaxEnergy = 0;
    let motionVelocity = 0;
    let angularVelocityDegSec = gyro?.available ? gyro.angularVelocityDegSec : 0;
    let avgConfidence = 0;

    if (this.hasPrevFrame) {
      // Whole-frame coarse pan prior handles fast sweeps and smooth painted walls seamlessly
      const coarsePan = this.estimateGlobalPanShift(this.halfPrevLuma, this.halfCurrLuma, hw, hh);
      const initCoarseDx = coarsePan.confidence > 0.35 ? coarsePan.dx : 0;
      const initCoarseDy = coarsePan.confidence > 0.35 ? coarsePan.dy : 0;

      const gridCols = 14;
      const gridRows = 10;
      const cellW = Math.floor((w - 16) / gridCols);
      const cellH = Math.floor((h - 16) / gridRows);

      const flowSamples: { x: number; y: number; dx: number; dy: number; conf: number }[] = [];

      for (let gyCell = 0; gyCell < gridRows; gyCell++) {
        for (let gxCell = 0; gxCell < gridCols; gxCell++) {
          const startX = 8 + gxCell * cellW;
          const startY = 8 + gyCell * cellH;

          let bestX = startX + (cellW >> 1);
          let bestY = startY + (cellH >> 1);
          let bestScore = 0.00008;

          for (let py = startY; py < startY + cellH; py += 2) {
            for (let px = startX; px < startX + cellW; px += 2) {
              const idx = py * w + px;
              const gx = this.gradX[idx];
              const gy = this.gradY[idx];
              const score = gx * gx + gy * gy;
              if (score > bestScore) {
                bestScore = score;
                bestX = px;
                bestY = py;
              }
            }
          }

          if (bestScore <= 0.00009) continue;

          const hx = bestX >> 1;
          const hy = bestY >> 1;
          let vx = initCoarseDx * 2;
          let vy = initCoarseDy * 2;

          if (hx > 4 && hx < hw - 5 && hy > 4 && hy < hh - 5) {
            const coarse = this.solveLucasKanade(
              this.halfPrevLuma,
              this.halfCurrLuma,
              hw,
              hx,
              hy,
              3,
              initCoarseDx,
              initCoarseDy
            );
            if (coarse.valid) {
              vx = coarse.dx * 2;
              vy = coarse.dy * 2;
            }
          }

          const fine = this.solveLucasKanade(
            this.prevLuma,
            this.currLuma,
            w,
            bestX,
            bestY,
            4,
            vx,
            vy
          );

          if (fine.valid) {
            const totalDx = fine.dx;
            const totalDy = fine.dy;
            const mag = Math.hypot(totalDx, totalDy);
            if (mag < 28) {
              flowSamples.push({
                x: bestX,
                y: bestY,
                dx: totalDx,
                dy: totalDy,
                conf: fine.confidence,
              });
            }
          }
        }
      }

      if (flowSamples.length >= 4 || coarsePan.confidence > 0.45) {
        let medianDx = initCoarseDx * 2;
        let medianDy = initCoarseDy * 2;
        avgConfidence = coarsePan.confidence * 0.65;

        if (flowSamples.length >= 4) {
          const dxs = flowSamples.map((s) => s.dx).sort((a, b) => a - b);
          const dys = flowSamples.map((s) => s.dy).sort((a, b) => a - b);
          const mid = Math.floor(flowSamples.length / 2);
          const rawMedianDx = dxs[mid];
          const rawMedianDy = dys[mid];

          // MAD-trimmed average (immune to moving foreground objects without under-estimating slow pans)
          const devX = flowSamples.map((s) => Math.abs(s.dx - rawMedianDx)).sort((a, b) => a - b);
          const devY = flowSamples.map((s) => Math.abs(s.dy - rawMedianDy)).sort((a, b) => a - b);
          const madX = Math.max(0.35, devX[mid] * 1.9);
          const madY = Math.max(0.35, devY[mid] * 1.9);

          let sumDx = 0;
          let sumDy = 0;
          let inlierWeight = 0;
          for (let i = 0; i < flowSamples.length; i++) {
            const s = flowSamples[i];
            if (Math.abs(s.dx - rawMedianDx) <= madX && Math.abs(s.dy - rawMedianDy) <= madY) {
              sumDx += s.dx * s.conf;
              sumDy += s.dy * s.conf;
              inlierWeight += s.conf;
            }
          }
          medianDx = inlierWeight > 0 ? sumDx / inlierWeight : rawMedianDx;
          medianDy = inlierWeight > 0 ? sumDy / inlierWeight : rawMedianDy;

          let confSum = 0;
          for (let i = 0; i < flowSamples.length; i++) {
            confSum += flowSamples[i].conf;
          }
          avgConfidence = Math.max(avgConfidence, confSum / flowSamples.length);
        }

        const motionMag = Math.hypot(medianDx, medianDy);
        motionVelocity = motionMag;
        parallaxEnergy = Math.min(1, motionMag / 4.5);

        const useGyroPose = Boolean(gyro?.available && config.isScanningSpace);
        if (useGyroPose && gyro) {
          this.pose.yaw = gyro.yaw + this.poseBias.yaw;
          this.pose.pitch = Math.max(-1.15, Math.min(1.15, gyro.pitch + this.poseBias.pitch));
          this.pose.roll = Math.max(-0.6, Math.min(0.6, gyro.roll + this.poseBias.roll));
          angularVelocityDegSec = gyro.angularVelocityDegSec;
          if (config.scan360Type !== 'object') {
            this.pose.x = 0;
            this.pose.y = 0;
            this.pose.z = 0;
          } else {
            const r = config.objectRadius;
            const theta = this.pose.yaw;
            this.pose.x = Math.sin(theta) * r;
            this.pose.z = -r + Math.cos(theta) * r;
            this.pose.y = -Math.sin(this.pose.pitch) * r * 0.35;
          }
        } else if (config.isScanningSpace && avgConfidence > 0.08) {
          // Exact pinhole rotation kinematics without stripping slow-pan subpixel displacement
          const effDx = motionMag > 0.06 ? medianDx : 0;
          const effDy = motionMag > 0.06 ? medianDy : 0;

          const yawDelta = Math.atan2(effDx, this.intrinsics.fx);
          const pitchDelta = Math.atan2(effDy, this.intrinsics.fy);
          const stepDeg = (Math.hypot(yawDelta, pitchDelta) * 180) / Math.PI;
          angularVelocityDegSec = stepDeg / dtSec;

          this.pose.yaw += yawDelta;
          this.pose.pitch = Math.max(-0.85, Math.min(0.85, this.pose.pitch + pitchDelta));

          if (config.scan360Type !== 'object') {
            this.pose.x = 0;
            this.pose.y = 0;
            this.pose.z = 0;
          } else {
            const r = config.objectRadius;
            const theta = this.pose.yaw;
            this.pose.x = Math.sin(theta) * r;
            this.pose.z = -r + Math.cos(theta) * r;
            this.pose.y = -Math.sin(this.pose.pitch) * r * 0.35;
          }
        } else {
          const stepDeg = (Math.atan2(motionMag, this.intrinsics.fx) * 180) / Math.PI;
          angularVelocityDegSec = Math.max(angularVelocityDegSec, stepDeg / dtSec);
        }

        for (let i = 0; i < flowSamples.length; i++) {
          const s = flowSamples[i];
          const resDx = s.dx - medianDx;
          const resDy = s.dy - medianDy;
          const residual = Math.hypot(resDx, resDy);
          const parallaxCue = Math.min(0.75, residual * 0.22 * s.conf);

          features.push({
            x: s.x / w,
            y: s.y / h,
            dx: s.dx,
            dy: s.dy,
            confidence: s.conf,
            depthEstimate: parallaxCue,
          });

          if (s.conf > 0.38 && residual < 4.5) {
            const radius = 12;
            const minX = Math.max(0, Math.floor(s.x - radius));
            const maxX = Math.min(w - 1, Math.ceil(s.x + radius));
            const minY = Math.max(0, Math.floor(s.y - radius));
            const maxY = Math.min(h - 1, Math.ceil(s.y + radius));

            for (let py = minY; py <= maxY; py++) {
              for (let px = minX; px <= maxX; px++) {
                const dist2 = (px - s.x) * (px - s.x) + (py - s.y) * (py - s.y);
                if (dist2 <= radius * radius) {
                  const idx = py * w + px;
                  const wgt = (1 - dist2 / (radius * radius)) * 0.14 * parallaxEnergy;
                  this.parallaxDepth[idx] =
                    this.parallaxDepth[idx] * (1 - wgt) + (0.36 + parallaxCue * 0.45) * wgt;
                }
              }
            }
          }
        }
      }
    }

    // 4. Disparity / Depth Synthesis:
    // When AI Neural Depth is ready, warp latest neural disparity by incremental camera rotation
    // so live preview stays edge-locked to currRgba instead of lagging behind!
    const neuralFresh =
      config.useNeuralDepth &&
      this.hasNeuralDepth &&
      performance.now() - this.neuralDepthUpdatedAt < 2500;

    if (neuralFresh) {
      const dYaw = this.pose.yaw - this.neuralPoseAtCapture.yaw;
      const dPitch = this.pose.pitch - this.neuralPoseAtCapture.pitch;
      // Rotate pixel grid from current frame back into capture frame coordinates
      const shiftX = Math.tan(dYaw) * this.intrinsics.fx;
      const shiftY = Math.tan(dPitch) * this.intrinsics.fy;
      const span = Math.max(1e-3, this.neuralDisparityMax - this.neuralDisparityMin);

      for (let y = 0; y < h; y++) {
        const sy = Math.max(0, Math.min(h - 1, y - shiftY));
        const y0 = Math.floor(sy);
        const y1 = Math.min(h - 1, y0 + 1);
        const fy = sy - y0;
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const sx = Math.max(0, Math.min(w - 1, x - shiftX));
          const x0 = Math.floor(sx);
          const x1 = Math.min(w - 1, x0 + 1);
          const fx = sx - x0;

          const d00 = this.neuralDisparity[y0 * w + x0];
          const d10 = this.neuralDisparity[y0 * w + x1];
          const d01 = this.neuralDisparity[y1 * w + x0];
          const d11 = this.neuralDisparity[y1 * w + x1];
          const disp = d00 + (d10 - d00) * fx + (d01 + (d11 - d01) * fx - (d00 + (d10 - d00) * fx)) * fy;

          const idx = row + x;
          this.warpedDisparity[idx] = disp;
          this.liveDisparity[idx] = disp;
          this.rawDepth[idx] = Math.max(0.04, Math.min(0.98, (disp - this.neuralDisparityMin) / span));
          this.confidence[idx] = 0.92;
        }
      }
      this.smoothedDepth.set(this.rawDepth);
    } else {
      if (config.scan360Type === 'object') {
        this.computeObjectDepth(w, h, rgba);
      } else {
        this.computeArchitecturalRoomDepth(w, h, config.parallaxWeight * parallaxEnergy * 0.45);
      }
      const passes = Math.max(2, Math.min(4, Math.round(config.smoothing) + 1));
      this.smoothedDepth.set(this.rawDepth);
      for (let p = 0; p < passes; p++) {
        this.bilateralPassHorizontal(w, h);
        this.bilateralPassVertical(w, h);
      }
      // Express CV depth as normalized disparity scale compatible with MultiViewAligner
      for (let i = 0; i < w * h; i++) {
        this.liveDisparity[i] = 0.25 + this.smoothedDepth[i] * 0.95;
      }
    }

    // 5. Non-Maximum-Suppressed Architectural Contour & Edge Detection (walls, corners, ceiling/floor seams, lights)
    this.contourMask.fill(0);
    let contourCount = 0;
    for (let y = 3; y < h - 3; y++) {
      const row = y * w;
      for (let x = 3; x < w - 3; x++) {
        const idx = row + x;
        const gx = Math.abs(this.gradX[idx]);
        const gy = Math.abs(this.gradY[idx]);
        const mag = this.gradMag[idx];

        const ddx = Math.abs(this.smoothedDepth[idx + 1] - this.smoothedDepth[idx - 1]);
        const ddy = Math.abs(this.smoothedDepth[idx + w] - this.smoothedDepth[idx - w]);
        const depthCrease = ddx + ddy;

        const isVerticalPeak =
          gx > 0.048 &&
          gx > gy * 1.35 &&
          mag >= this.gradMag[idx - 1] &&
          mag >= this.gradMag[idx + 1];
        const isHorizontalPeak =
          gy > 0.048 &&
          gy > gx * 1.35 &&
          mag >= this.gradMag[idx - w] &&
          mag >= this.gradMag[idx + w];

        const isCorner =
          gx > 0.052 &&
          gy > 0.052 &&
          mag > 0.115 &&
          mag >= this.gradMag[idx - 1] &&
          mag >= this.gradMag[idx + 1] &&
          mag >= this.gradMag[idx - w] &&
          mag >= this.gradMag[idx + w];

        if (isCorner) {
          this.contourMask[idx] = 2;
          contourCount++;
        } else if (isVerticalPeak || isHorizontalPeak || depthCrease > 0.045) {
          this.contourMask[idx] = 1;
          contourCount++;
        }
      }
    }

    // Save exact frame snapshot in temporal ring buffer for async AI & contour pairing
    const snapshot: FrameSnapshot = {
      frameId,
      width: w,
      height: h,
      rgba: new Uint8ClampedArray(rgba),
      luma: new Float32Array(this.currLuma),
      contourMask: new Uint8Array(this.contourMask),
      pose: { ...this.pose },
      gyroUsed: Boolean(gyro?.available),
      contourCount,
      motionVelocity,
      angularVelocityDegSec,
      timestamp: performance.now(),
    };
    this.snapshotRing.push(snapshot);
    if (this.snapshotRing.length > this.maxSnapshots) {
      this.snapshotRing.shift();
    }

    this.prevLuma.set(this.currLuma);
    this.halfPrevLuma.set(this.halfCurrLuma);
    this.hasPrevFrame = true;

    const poseDelta =
      Math.hypot(
        this.pose.x - this.lastKeyframePose.x,
        this.pose.y - this.lastKeyframePose.y,
        this.pose.z - this.lastKeyframePose.z
      ) +
      Math.abs(this.pose.yaw - this.lastKeyframePose.yaw) * 1.5 +
      Math.abs(this.pose.pitch - this.lastKeyframePose.pitch) * 1.5;

    return {
      frameId,
      width: w,
      height: h,
      depth: this.smoothedDepth,
      disparity: this.liveDisparity,
      rgba,
      confidence: this.confidence,
      contourMask: this.contourMask,
      contourCount,
      features,
      pose: { ...this.pose },
      parallaxEnergy,
      motionVelocity,
      angularVelocityDegSec,
      avgConfidence,
      keyframeRecommended: config.scan360Type !== 'none' ? poseDelta > 0.14 : poseDelta > 0.15,
      isNeuralSynced: neuralFresh,
    };
  }

  private computeArchitecturalRoomDepth(w: number, h: number, pBlend: number): void {
    const ceilMinY = Math.floor(h * 0.12);
    const ceilMaxY = Math.floor(h * 0.38);
    const floorMinY = Math.floor(h * 0.62);
    const floorMaxY = Math.floor(h * 0.88);
    const midMinY = Math.floor(h * 0.24);
    const midMaxY = Math.floor(h * 0.76);

    for (let x = 0; x < w; x++) {
      let bestCeilY = Math.floor(h * 0.22);
      let bestCeilScore = 0.045;
      for (let y = ceilMinY; y <= ceilMaxY; y++) {
        const s = Math.abs(this.gradY[y * w + x]);
        if (s > bestCeilScore) {
          bestCeilScore = s;
          bestCeilY = y;
        }
      }
      this.ceilingSeamRow[x] = bestCeilY;

      let bestFloorY = Math.floor(h * 0.72);
      let bestFloorScore = 0.045;
      for (let y = floorMinY; y <= floorMaxY; y++) {
        const s = Math.abs(this.gradY[y * w + x]);
        if (s > bestFloorScore) {
          bestFloorScore = s;
          bestFloorY = y;
        }
      }
      this.floorSeamRow[x] = bestFloorY;

      let vEnergy = 0;
      for (let y = midMinY; y <= midMaxY; y += 2) {
        const idx = y * w + x;
        const gx = Math.abs(this.gradX[idx]);
        const gy = Math.abs(this.gradY[idx]);
        if (gx > gy * 1.4 && gx > 0.06) {
          vEnergy += gx;
        }
      }
      this.colCornerScore[x] = vEnergy / ((midMaxY - midMinY) * 0.5);
    }

    this.smoothArray1D(this.ceilingSeamRow, 9);
    this.smoothArray1D(this.floorSeamRow, 9);
    this.smoothArray1D(this.colCornerScore, 4);

    let cornerX = w * 0.5;
    let peakCorner = 0.025;
    for (let x = Math.floor(w * 0.22); x <= Math.floor(w * 0.78); x++) {
      if (this.colCornerScore[x] > peakCorner) {
        peakCorner = this.colCornerScore[x];
        cornerX = x;
      }
    }

    for (let y = 0; y < h; y++) {
      const ny = y / Math.max(1, h - 1);
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const ceilY = this.ceilingSeamRow[x];
        const floorY = this.floorSeamRow[x];

        const distFromCorner = Math.abs(x - cornerX) / w;
        const wallFold = 0.3 + distFromCorner * 0.24;

        let layoutDepth = wallFold;
        if (y < ceilY) {
          const t = (ceilY - y) / Math.max(8, ceilY);
          layoutDepth = wallFold + t * 0.36;
        } else if (y > floorY) {
          const t = (y - floorY) / Math.max(8, h - floorY);
          layoutDepth = wallFold + t * 0.44;
        }

        const regEdge = this.smoothSharpness[idx];
        const lowerForeground = ny > 0.38 ? (ny - 0.38) * 0.22 : 0;
        const foregroundPop = Math.min(0.22, regEdge * 0.18 + lowerForeground * regEdge);

        const baseDepth = layoutDepth + foregroundPop;
        const pDiff = Math.max(-0.14, Math.min(0.18, this.parallaxDepth[idx] - 0.45));
        const combined = baseDepth + pDiff * pBlend;

        this.rawDepth[idx] = Math.max(0.08, Math.min(0.95, combined));
        this.confidence[idx] = Math.min(1, 0.48 + regEdge * 0.32 + pBlend * 0.2);
      }
    }
  }

  private computeObjectDepth(w: number, h: number, rgba: Uint8ClampedArray): void {
    let bgR = 0;
    let bgG = 0;
    let bgB = 0;
    let bgSamples = 0;
    const border = 6;

    for (let y = 0; y < h; y += 2) {
      for (let x = 0; x < w; x += 2) {
        if (x < border || x >= w - border || y < border) {
          const i4 = (y * w + x) * 4;
          bgR += rgba[i4];
          bgG += rgba[i4 + 1];
          bgB += rgba[i4 + 2];
          bgSamples++;
        }
      }
    }
    if (bgSamples > 0) {
      bgR /= bgSamples;
      bgG /= bgSamples;
      bgB /= bgSamples;
    }

    for (let y = 0; y < h; y++) {
      const ny = (y / Math.max(1, h - 1)) * 2 - 1;
      for (let x = 0; x < w; x++) {
        const nx = (x / Math.max(1, w - 1)) * 2 - 1;
        const radial2 = nx * nx + ny * ny;
        const idx = y * w + x;
        const i4 = idx * 4;

        const dr = (rgba[i4] - bgR) / 255;
        const dg = (rgba[i4 + 1] - bgG) / 255;
        const db = (rgba[i4 + 2] - bgB) / 255;
        const bgDiff = Math.min(1, Math.hypot(dr, dg, db) * 1.85);
        const centerPrior = Math.max(0, 1 - radial2 * 0.95);
        const edgeBoost = this.smoothSharpness[idx] * 0.25;

        const fgScore = Math.max(0, Math.min(1, centerPrior * 0.58 + bgDiff * 0.34 + edgeBoost));
        this.rawDepth[idx] = 0.12 + fgScore * 0.78;
        this.confidence[idx] = Math.min(1, 0.4 + fgScore * 0.55);
      }
    }
  }

  private smoothArray1D(arr: Float32Array, radius: number): void {
    const n = arr.length;
    const copy = new Float32Array(arr);
    for (let i = 0; i < n; i++) {
      let sum = 0;
      let count = 0;
      const a = Math.max(0, i - radius);
      const b = Math.min(n - 1, i + radius);
      for (let j = a; j <= b; j++) {
        sum += copy[j];
        count++;
      }
      arr[i] = sum / Math.max(1, count);
    }
  }

  private boxSmoothMap(
    src: Float32Array,
    dst: Float32Array,
    w: number,
    h: number,
    radius: number
  ): void {
    const tmp = this.tempDepth;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let sum = 0;
        let cnt = 0;
        const a = Math.max(0, x - radius);
        const b = Math.min(w - 1, x + radius);
        for (let k = a; k <= b; k++) {
          sum += src[row + k];
          cnt++;
        }
        tmp[row + x] = sum / cnt;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let sum = 0;
        let cnt = 0;
        const a = Math.max(0, y - radius);
        const b = Math.min(h - 1, y + radius);
        for (let k = a; k <= b; k++) {
          sum += tmp[k * w + x];
          cnt++;
        }
        dst[y * w + x] = sum / cnt;
      }
    }
  }

  private sampleBilinear(arr: Float32Array, stride: number, h: number, x: number, y: number): number {
    const cx = Math.max(0, Math.min(stride - 1.001, x));
    const cy = Math.max(0, Math.min(h - 1.001, y));
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const fx = cx - x0;
    const fy = cy - y0;
    const idx = y0 * stride + x0;
    const a = arr[idx];
    const b = arr[idx + 1];
    const c = arr[idx + stride];
    const d = arr[idx + stride + 1];
    return a + (b - a) * fx + (c + (d - c) * fx - (a + (b - a) * fx)) * fy;
  }

  /**
   * Whole-frame 1D gradient-invariant cross-correlation on half-resolution image
   * so panning across smooth painted walls keeps tracking without stalling on Wall 1.
   */
  private estimateGlobalPanShift(
    prev: Float32Array,
    curr: Float32Array,
    w: number,
    h: number
  ): { dx: number; dy: number; confidence: number } {
    const maxShiftX = 14;
    const maxShiftY = 7;
    const marginX = maxShiftX + 2;
    const marginY = maxShiftY + 2;

    let bestDx = 0;
    let bestDy = 0;
    let bestSad = Infinity;
    let zeroSad = 0;

    // Coarse 2px step search over ±14 half-px (±28 full-px = ~14°/frame!)
    for (let dy = -maxShiftY; dy <= maxShiftY; dy += 2) {
      for (let dx = -maxShiftX; dx <= maxShiftX; dx += 2) {
        let sad = 0;
        let samples = 0;
        for (let y = marginY; y < h - marginY; y += 4) {
          const rowP = y * w;
          const rowC = (y + dy) * w + dx;
          for (let x = marginX; x < w - marginX; x += 4) {
            sad += Math.abs(curr[rowC + x] - prev[rowP + x]);
            samples++;
          }
        }
        const meanSad = sad / Math.max(1, samples);
        if (dx === 0 && dy === 0) zeroSad = meanSad;
        if (meanSad < bestSad) {
          bestSad = meanSad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }

    // Refine 1px around coarse minimum + store 3x3 SAD grid for subpixel quadratic fit
    const cx = bestDx;
    const cy = bestDy;
    const sadGrid = new Float64Array(9);
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        const dx = cx + ox;
        const dy = cy + oy;
        let sad = 0;
        let samples = 0;
        for (let y = marginY; y < h - marginY; y += 3) {
          const rowP = y * w;
          const rowC = (y + dy) * w + dx;
          for (let x = marginX; x < w - marginX; x += 3) {
            sad += Math.abs(curr[rowC + x] - prev[rowP + x]);
            samples++;
          }
        }
        const meanSad = sad / Math.max(1, samples);
        sadGrid[(oy + 1) * 3 + (ox + 1)] = meanSad;
        if (meanSad < bestSad) {
          bestSad = meanSad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }

    // Subpixel parabolic interpolation along X and Y around (cx, cy) if minimum is interior
    let subDx = bestDx;
    let subDy = bestDy;
    if (bestDx === cx && bestDy === cy) {
      const c0 = sadGrid[4];
      const denomX = sadGrid[3] - 2 * c0 + sadGrid[5];
      if (denomX > 1e-6) {
        subDx += Math.max(-0.5, Math.min(0.5, (0.5 * (sadGrid[3] - sadGrid[5])) / denomX));
      }
      const denomY = sadGrid[1] - 2 * c0 + sadGrid[7];
      if (denomY > 1e-6) {
        subDy += Math.max(-0.5, Math.min(0.5, (0.5 * (sadGrid[1] - sadGrid[7])) / denomY));
      }
    }

    const improvement = Math.max(0, zeroSad - bestSad);
    const confidence =
      Math.abs(subDx) < 0.08 && Math.abs(subDy) < 0.08
        ? bestSad < 0.08
          ? 0.5
          : 0.1
        : Math.min(1, improvement / Math.max(0.012, bestSad * 0.9));
    return { dx: subDx, dy: subDy, confidence };
  }

  private solveLucasKanade(
    prev: Float32Array,
    curr: Float32Array,
    stride: number,
    cx: number,
    cy: number,
    radius: number,
    initVx: number,
    initVy: number
  ): { dx: number; dy: number; confidence: number; valid: boolean } {
    const h = curr.length / stride;
    if (
      cx - radius - 1 < 0 ||
      cx + radius + 1 >= stride ||
      cy - radius - 1 < 0 ||
      cy + radius + 1 >= h
    ) {
      return { dx: initVx, dy: initVy, confidence: 0, valid: false };
    }

    let sxx = 0;
    let syy = 0;
    let sxy = 0;
    for (let oy = -radius; oy <= radius; oy++) {
      const py = cy + oy;
      for (let ox = -radius; ox <= radius; ox++) {
        const px = cx + ox;
        const pIdx = py * stride + px;
        const ix = 0.5 * (prev[pIdx + 1] - prev[pIdx - 1]);
        const iy = 0.5 * (prev[pIdx + stride] - prev[pIdx - stride]);
        sxx += ix * ix;
        syy += iy * iy;
        sxy += ix * iy;
      }
    }

    const det = sxx * syy - sxy * sxy;
    if (det < 2e-6) {
      return { dx: initVx, dy: initVy, confidence: 0, valid: false };
    }

    let vx = initVx;
    let vy = initVy;

    // 3 Gauss-Newton warping iterations prevent 30% motion attenuation on turns > 1.5px/frame
    for (let iter = 0; iter < 3; iter++) {
      const tx = cx + vx;
      const ty = cy + vy;
      if (tx - radius < 1 || tx + radius >= stride - 1 || ty - radius < 1 || ty + radius >= h - 1) {
        return { dx: initVx, dy: initVy, confidence: 0, valid: false };
      }

      let sxt = 0;
      let syt = 0;
      for (let oy = -radius; oy <= radius; oy++) {
        const py = cy + oy;
        const qy = ty + oy;
        for (let ox = -radius; ox <= radius; ox++) {
          const px = cx + ox;
          const qx = tx + ox;
          const pIdx = py * stride + px;
          const ix = 0.5 * (prev[pIdx + 1] - prev[pIdx - 1]);
          const iy = 0.5 * (prev[pIdx + stride] - prev[pIdx - stride]);
          const currVal = this.sampleBilinear(curr, stride, h, qx, qy);
          const it = currVal - prev[pIdx];
          sxt += ix * it;
          syt += iy * it;
        }
      }

      const stepDx = (-syy * sxt + sxy * syt) / det;
      const stepDy = (sxy * sxt - sxx * syt) / det;
      if (!Number.isFinite(stepDx) || !Number.isFinite(stepDy)) {
        return { dx: initVx, dy: initVy, confidence: 0, valid: false };
      }
      vx += Math.max(-3.5, Math.min(3.5, stepDx));
      vy += Math.max(-3.5, Math.min(3.5, stepDy));
      if (Math.abs(stepDx) < 0.03 && Math.abs(stepDy) < 0.03) break;
    }

    if (Math.hypot(vx - initVx, vy - initVy) > 7.5) {
      return { dx: initVx, dy: initVy, confidence: 0, valid: false };
    }

    const trace = sxx + syy;
    const confidence = Math.min(1, Math.sqrt(det) / Math.max(1e-4, trace * 0.5));
    return { dx: vx, dy: vy, confidence, valid: true };
  }

  private bilateralPassHorizontal(w: number, h: number): void {
    const src = this.smoothedDepth;
    const dst = this.tempDepth;
    const rgba = this.currRgba;

    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        const i4 = idx * 4;
        const centerD = src[idx];
        const cR = rgba[i4] / 255;
        const cG = rgba[i4 + 1] / 255;
        const cB = rgba[i4 + 2] / 255;
        let sum = centerD;
        let wSum = 1;

        for (let k = -3; k <= 3; k++) {
          if (k === 0) continue;
          const nx = x + k;
          if (nx < 0 || nx >= w) continue;
          const nIdx = row + nx;
          const n4 = nIdx * 4;
          const dr = rgba[n4] / 255 - cR;
          const dg = rgba[n4 + 1] / 255 - cG;
          const db = rgba[n4 + 2] / 255 - cB;
          const dc2 = dr * dr + dg * dg + db * db;
          const dd = src[nIdx] - centerD;
          const weight = Math.exp(-(k * k) / 9.0 - dc2 / 0.018 - (dd * dd) / 0.05);
          sum += src[nIdx] * weight;
          wSum += weight;
        }
        dst[idx] = sum / wSum;
      }
    }
  }

  private bilateralPassVertical(w: number, h: number): void {
    const src = this.tempDepth;
    const dst = this.smoothedDepth;
    const rgba = this.currRgba;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const i4 = idx * 4;
        const centerD = src[idx];
        const cR = rgba[i4] / 255;
        const cG = rgba[i4 + 1] / 255;
        const cB = rgba[i4 + 2] / 255;
        let sum = centerD;
        let wSum = 1;

        for (let k = -3; k <= 3; k++) {
          if (k === 0) continue;
          const ny = y + k;
          if (ny < 0 || ny >= h) continue;
          const nIdx = ny * w + x;
          const n4 = nIdx * 4;
          const dr = rgba[n4] / 255 - cR;
          const dg = rgba[n4 + 1] / 255 - cG;
          const db = rgba[n4 + 2] / 255 - cB;
          const dc2 = dr * dr + dg * dg + db * db;
          const dd = src[nIdx] - centerD;
          const weight = Math.exp(-(k * k) / 9.0 - dc2 / 0.018 - (dd * dd) / 0.05);
          sum += src[nIdx] * weight;
          wSum += weight;
        }
        dst[idx] = sum / wSum;
      }
    }
  }
}
