import * as THREE from 'three';
import type { CameraIntrinsics, CameraPose } from '../types/scanner';
import type { SpatialCubeGrid } from './spatialCubeGrid';

const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _quat = new THREE.Quaternion();
const _mat4 = new THREE.Matrix4();
const _invMat4 = new THREE.Matrix4();
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();

export function createCameraIntrinsics(
  width: number,
  height: number,
  verticalFovDeg = 54
): CameraIntrinsics {
  const fy = (height * 0.5) / Math.tan((verticalFovDeg * Math.PI) / 360);
  return {
    width,
    height,
    fx: fy,
    fy,
    cx: width * 0.5,
    cy: height * 0.5,
  };
}

export function poseToMatrix(pose: CameraPose, out = new THREE.Matrix4()): THREE.Matrix4 {
  _euler.set(pose.pitch, pose.yaw, pose.roll, 'YXZ');
  _quat.setFromEuler(_euler);
  _v1.set(pose.x, pose.y, pose.z);
  return out.compose(_v1, _quat, _v2.set(1, 1, 1));
}

function solveSymmetric6x6(A: Float64Array, b: Float64Array, out: Float64Array): boolean {
  // Gaussian elimination with partial pivoting on small 6x6 system
  const M = new Float64Array(36);
  const rhs = new Float64Array(6);
  M.set(A);
  rhs.set(b);

  for (let col = 0; col < 6; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col * 6 + col]);
    for (let row = col + 1; row < 6; row++) {
      const v = Math.abs(M[row * 6 + col]);
      if (v > maxVal) {
        maxVal = v;
        pivot = row;
      }
    }
    if (maxVal < 1e-10) return false;

    if (pivot !== col) {
      for (let k = col; k < 6; k++) {
        const tmp = M[col * 6 + k];
        M[col * 6 + k] = M[pivot * 6 + k];
        M[pivot * 6 + k] = tmp;
      }
      const tr = rhs[col];
      rhs[col] = rhs[pivot];
      rhs[pivot] = tr;
    }

    const invDiag = 1 / M[col * 6 + col];
    for (let row = col + 1; row < 6; row++) {
      const factor = M[row * 6 + col] * invDiag;
      if (Math.abs(factor) < 1e-12) continue;
      for (let k = col; k < 6; k++) {
        M[row * 6 + k] -= factor * M[col * 6 + k];
      }
      rhs[row] -= factor * rhs[col];
    }
  }

  for (let row = 5; row >= 0; row--) {
    let sum = rhs[row];
    for (let k = row + 1; k < 6; k++) {
      sum -= M[row * 6 + k] * out[k];
    }
    out[row] = sum / M[row * 6 + row];
    if (!Number.isFinite(out[row])) return false;
  }
  return true;
}

export interface MetricPointmapResult {
  pointCount: number;
  validCount: number;
  gridCols: number;
  gridRows: number;
}

export interface AlignmentResult {
  pose: CameraPose;
  scale: number;
  shift: number;
  matchedScalePairs: number;
  icpInliers: number;
  residualCm: number;
}

export interface ContourAnchor {
  key: string;
  ix: number;
  iy: number;
  iz: number;
  x: number;
  y: number;
  z: number;
  edgeType: 1 | 2;
  hits: number;
  keyframeId: number;
}

export interface ContourFitResult {
  accepted: boolean;
  fitScore: number;
  isInitialAnchor: boolean;
  alignedPose: CameraPose;
  matchedCount: number;
  overlapCount: number;
  candidateCount: number;
  anchoredCount: number;
}

const CONTOUR_CELL_SIZE = 0.11;
const MAX_CONTOUR_ANCHORS = 12_000;

export function sampleContourMaskBlock(
  contourMask: Uint8Array,
  px: number,
  py: number,
  step: number,
  width: number,
  height: number
): 0 | 1 | 2 {
  const maxX = Math.min(width - 1, px + Math.max(0, step - 1));
  const maxY = Math.min(height - 1, py + Math.max(0, step - 1));
  let best: 0 | 1 | 2 = 0;
  for (let y = py; y <= maxY; y++) {
    const row = y * width;
    for (let x = px; x <= maxX; x++) {
      const v = contourMask[row + x];
      if (v === 2) return 2;
      if (v === 1) best = 1;
    }
  }
  return best;
}

/**
 * Multi-View Neural Reconstruction Aligner combining:
 * 1. Depth-Anything-V2 affine disparity scale-shift alignment (1/Z = a*D + b)
 * 2. AliceVision-style silhouette flying-pixel & grazing-angle filtering
 * 3. MUSt3R-inspired Point-to-Plane ICP 6-DoF registration against unified 3D cube map
 * 4. Persistent 3D Contour Anchor Memory & Contour-Fit Gating
 */
export class MultiViewAligner {
  private hasScale = false;
  private globalScale = 0.9;
  private globalShift = 0.2;

  // Persistent 3D Structural Contour Memory (walls, ceiling/floor seams, corners, lights)
  private contourMemory = new Map<string, ContourAnchor>();

  // Scratch sparse Z-buffer projected from existing 3D cube map
  private mapInvZBuffer = new Float32Array(320 * 240);
  private mapColorR = new Float32Array(320 * 240);
  private mapColorG = new Float32Array(320 * 240);
  private mapColorB = new Float32Array(320 * 240);
  private denoisedZScratch = new Float32Array(320 * 240);
  private mapBufferCount = 0;

  reset(): void {
    this.hasScale = false;
    this.globalScale = 0.22;
    this.globalShift = 0.14;
    this.contourMemory.clear();
  }

  getAnchoredEdgeCount(): number {
    return this.contourMemory.size;
  }

  eraseContoursWithinSphere(cx: number, cy: number, cz: number, radius: number): number {
    const r2 = radius * radius;
    let removed = 0;
    for (const [key, anchor] of this.contourMemory) {
      const dx = anchor.x - cx;
      const dy = anchor.y - cy;
      const dz = anchor.z - cz;
      if (dx * dx + dy * dy + dz * dz <= r2) {
        this.contourMemory.delete(key);
        removed++;
      }
    }
    return removed;
  }

  getAffineParams(): { scale: number; shift: number; calibrated: boolean } {
    return {
      scale: this.globalScale,
      shift: this.globalShift,
      calibrated: this.hasScale,
    };
  }

  private findNearestContourAnchor(
    x: number,
    y: number,
    z: number,
    maxDist: number
  ): { anchor: ContourAnchor; dist: number } | null {
    const s = CONTOUR_CELL_SIZE;
    const cx = Math.round(x / s);
    const cy = Math.round(y / s);
    const cz = Math.round(z / s);
    const cellRange = Math.min(4, Math.ceil(maxDist / s));
    const maxDist2 = maxDist * maxDist;

    let best: ContourAnchor | null = null;
    let bestD2 = maxDist2;

    for (let dx = -cellRange; dx <= cellRange; dx++) {
      for (let dy = -cellRange; dy <= cellRange; dy++) {
        for (let dz = -cellRange; dz <= cellRange; dz++) {
          const anchor = this.contourMemory.get(`${cx + dx},${cy + dy},${cz + dz}`);
          if (!anchor) continue;
          const ddx = anchor.x - x;
          const ddy = anchor.y - y;
          const ddz = anchor.z - z;
          const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (d2 < bestD2) {
            bestD2 = d2;
            best = anchor;
          }
        }
      }
    }

    return best ? { anchor: best, dist: Math.sqrt(bestD2) } : null;
  }

  private upsertContourAnchor(
    x: number,
    y: number,
    z: number,
    edgeType: 1 | 2,
    keyframeId: number
  ): void {
    const s = CONTOUR_CELL_SIZE;
    const ix = Math.round(x / s);
    const iy = Math.round(y / s);
    const iz = Math.round(z / s);
    const key = `${ix},${iy},${iz}`;

    const existing = this.contourMemory.get(key);
    if (existing) {
      const w = Math.min(18, existing.hits);
      const nw = existing.edgeType === 2 || edgeType === 2 ? 1.5 : 1.0;
      const inv = 1 / (w + nw);
      existing.x = (existing.x * w + x * nw) * inv;
      existing.y = (existing.y * w + y * nw) * inv;
      existing.z = (existing.z * w + z * nw) * inv;
      if (edgeType === 2) existing.edgeType = 2;
      if (existing.keyframeId !== keyframeId) {
        existing.hits = Math.min(64, existing.hits + 1);
        existing.keyframeId = keyframeId;
      }
      return;
    }

    if (this.contourMemory.size >= MAX_CONTOUR_ANCHORS) return;

    this.contourMemory.set(key, {
      key,
      ix,
      iy,
      iz,
      x,
      y,
      z,
      edgeType,
      hits: 1,
      keyframeId,
    });
  }

  /**
   * Aligns candidate structural room contours (walls, ceiling/floor seams, corners, lights)
   * against the persistent 3D Contour Memory and gates whether the new frame is consistent
   * enough to expand the unified cube room.
   */
  evaluateAndRefineContourFit(
    initialPose: CameraPose,
    contourMask: Uint8Array,
    camPositions: Float32Array,
    camConfidence: Float32Array,
    gridCols: number,
    gridRows: number,
    step: number,
    frameWidth: number,
    frameHeight: number,
    keyframeId: number,
    minFitRatio: number,
    requireContourFit: boolean,
    lockTranslation: boolean,
    commitIfAccepted = true,
    orbLocked = false
  ): ContourFitResult {
    // Collect camera-space structural edge points using NMS-safe block sampling
    const candidates: { lx: number; ly: number; lz: number; edgeType: 1 | 2 }[] = [];
    for (let gy = 0; gy < gridRows; gy++) {
      const py = gy * step;
      for (let gx = 0; gx < gridCols; gx++) {
        const px = gx * step;
        const pIdx = gy * gridCols + gx;
        if (camConfidence[pIdx] <= 0) continue;

        const edgeType = sampleContourMaskBlock(
          contourMask,
          px,
          py,
          step,
          frameWidth,
          frameHeight
        );
        if (edgeType === 0) continue;

        const vIdx = pIdx * 3;
        candidates.push({
          lx: camPositions[vIdx],
          ly: camPositions[vIdx + 1],
          lz: camPositions[vIdx + 2],
          edgeType,
        });
      }
    }

    // Downsample evenly up to ~300 edge samples for sub-millisecond contour ICP & scoring
    const stride = candidates.length > 300 ? Math.ceil(candidates.length / 300) : 1;

    if (candidates.length < 6) {
      return {
        accepted: !requireContourFit || this.contourMemory.size < 25,
        fitScore: 0,
        isInitialAnchor: this.contourMemory.size < 25,
        alignedPose: { ...initialPose },
        matchedCount: 0,
        overlapCount: 0,
        candidateCount: candidates.length,
        anchoredCount: this.contourMemory.size,
      };
    }

    // Bootstrap Contour Memory on initial keyframe(s)
    if (this.contourMemory.size < 25) {
      poseToMatrix(initialPose, _mat4);
      const m = _mat4.elements;
      if (commitIfAccepted) {
        for (let i = 0; i < candidates.length; i++) {
          const c = candidates[i];
          const wx = m[0] * c.lx + m[4] * c.ly + m[8] * c.lz + m[12];
          const wy = m[1] * c.lx + m[5] * c.ly + m[9] * c.lz + m[13];
          const wz = m[2] * c.lx + m[6] * c.ly + m[10] * c.lz + m[14];
          this.upsertContourAnchor(wx, wy, wz, c.edgeType, keyframeId);
        }
      }
      return {
        accepted: true,
        fitScore: 100,
        isInitialAnchor: true,
        alignedPose: { ...initialPose },
        matchedCount: candidates.length,
        overlapCount: candidates.length,
        candidateCount: candidates.length,
        anchoredCount: this.contourMemory.size,
      };
    }

    // Coarse +/-17 deg yaw hypothesis sweep if ORB didn't lock, rescuing fast pans across corners
    const alignedPose: CameraPose = { ...initialPose };
    if (!orbLocked && stride > 0) {
      const yawOffsets = [0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3];
      let bestYaw = initialPose.yaw;
      let bestScore = -1e9;
      for (let yi = 0; yi < yawOffsets.length; yi++) {
        const testPose: CameraPose = { ...initialPose, yaw: initialPose.yaw + yawOffsets[yi] };
        poseToMatrix(testPose, _mat4);
        const tm = _mat4.elements;
        let strict = 0;
        let near = 0;
        for (let i = 0; i < candidates.length; i += stride * 2) {
          const c = candidates[i];
          const wx = tm[0] * c.lx + tm[4] * c.ly + tm[8] * c.lz + tm[12];
          const wy = tm[1] * c.lx + tm[5] * c.ly + tm[9] * c.lz + tm[13];
          const wz = tm[2] * c.lx + tm[6] * c.ly + tm[10] * c.lz + tm[14];
          const nearest = this.findNearestContourAnchor(wx, wy, wz, 0.6);
          if (!nearest) continue;
          if (nearest.dist <= 0.34) strict++;
          else near++;
        }
        const score = strict * 2.0 - near * 0.45 - (yi === 0 ? 0 : 0.4);
        if (score > bestScore) {
          bestScore = score;
          bestYaw = testPose.yaw;
        }
      }
      alignedPose.yaw = bestYaw;
    }

    // 3-iteration damped 6-DoF Contour-to-Contour Edge ICP refinement
    const A = new Float64Array(36);
    const b = new Float64Array(6);
    const delta = new Float64Array(6);

    for (let iter = 0; iter < 3; iter++) {
      poseToMatrix(alignedPose, _mat4);
      const m = _mat4.elements;
      A.fill(0);
      b.fill(0);
      let pairs = 0;

      for (let i = 0; i < candidates.length; i += stride) {
        const c = candidates[i];
        const wx = m[0] * c.lx + m[4] * c.ly + m[8] * c.lz + m[12];
        const wy = m[1] * c.lx + m[5] * c.ly + m[9] * c.lz + m[13];
        const wz = m[2] * c.lx + m[6] * c.ly + m[10] * c.lz + m[14];

        const nearest = this.findNearestContourAnchor(wx, wy, wz, 0.62);
        if (!nearest) continue;

        const qx = nearest.anchor.x;
        const qy = nearest.anchor.y;
        const qz = nearest.anchor.z;

        const rx = wx - alignedPose.x;
        const ry = wy - alignedPose.y;
        const rz = wz - alignedPose.z;

        // Corner junctions (edgeType === 2) get stronger lock weight than straight edge segments
        const w = (c.edgeType === 2 || nearest.anchor.edgeType === 2 ? 1.85 : 1.0) /
          (0.06 + nearest.dist);

        // Point-to-Point linearized residual on all 3 axes for edges & corners:
        // d(P_w) = dt + dω × (P_w - cam)
        const ex = wx - qx;
        const ey = wy - qy;
        const ez = wz - qz;

        const rows: [number[], number][] = [
          [[1, 0, 0, 0, rz, -ry], ex],
          [[0, 1, 0, -rz, 0, rx], ey],
          [[0, 0, 1, ry, -rx, 0], ez],
        ];

        for (let axis = 0; axis < 3; axis++) {
          const [J, err] = rows[axis];
          for (let row = 0; row < 6; row++) {
            const jw = J[row] * w;
            b[row] -= jw * err;
            for (let col = row; col < 6; col++) {
              A[row * 6 + col] += jw * J[col];
            }
          }
        }
        pairs++;
      }

      if (pairs < 6) break;

      for (let row = 0; row < 6; row++) {
        for (let col = 0; col < row; col++) {
          A[row * 6 + col] = A[col * 6 + row];
        }
      }

      const transReg = lockTranslation ? 1e6 : 52.0;
      const rotReg = 30.0;
      A[0] += transReg;
      A[7] += transReg;
      A[14] += transReg;
      A[21] += rotReg;
      A[28] += rotReg;
      A[35] += rotReg;

      if (!solveSymmetric6x6(A, b, delta)) break;
      const tNorm = Math.hypot(delta[0], delta[1], delta[2]);
      const rNorm = Math.hypot(delta[3], delta[4], delta[5]);
      if (tNorm > 0.12 || rNorm > 0.08) break;

      if (!lockTranslation) {
        alignedPose.x += delta[0] * 0.5;
        alignedPose.y += delta[1] * 0.5;
        alignedPose.z += delta[2] * 0.5;
      }
      alignedPose.pitch = Math.max(-0.85, Math.min(0.85, alignedPose.pitch + delta[3] * 0.5));
      alignedPose.yaw += delta[4] * 0.5;
      alignedPose.roll = Math.max(-0.45, Math.min(0.45, alignedPose.roll + delta[5] * 0.5));
    }

    // Score final contour fit against saved Contour Memory
    poseToMatrix(alignedPose, _mat4);
    const fm = _mat4.elements;
    let strictMatches = 0;
    let nearMisses = 0;
    let frontierEdges = 0;

    for (let i = 0; i < candidates.length; i += stride) {
      const c = candidates[i];
      const wx = fm[0] * c.lx + fm[4] * c.ly + fm[8] * c.lz + fm[12];
      const wy = fm[1] * c.lx + fm[5] * c.ly + fm[9] * c.lz + fm[13];
      const wz = fm[2] * c.lx + fm[6] * c.ly + fm[10] * c.lz + fm[14];

      const nearest = this.findNearestContourAnchor(wx, wy, wz, 0.42);
      if (!nearest) {
        frontierEdges++;
      } else if (nearest.dist <= 0.28) {
        strictMatches++;
      } else {
        nearMisses++;
      }
    }

    const sampledCount = Math.max(1, Math.ceil(candidates.length / stride));
    const frontierRatio = frontierEdges / sampledCount;
    const overlapCount = strictMatches + nearMisses;
    let fitRatio = 0;
    if (overlapCount >= 10) {
      fitRatio = strictMatches / overlapCount;
      if (orbLocked && fitRatio >= minFitRatio * 0.45) {
        fitRatio = Math.max(fitRatio, minFitRatio);
      } else if (frontierEdges >= 16 && frontierRatio >= 0.55) {
        // Swept cleanly into an adjacent wall with mostly frontier edges — allow room expansion
        fitRatio = Math.max(fitRatio, Math.max(0.68, minFitRatio));
      } else if (frontierEdges >= 12 && frontierRatio >= 0.35 && strictMatches >= 3) {
        fitRatio = Math.max(fitRatio, Math.max(0.68, minFitRatio));
      }
    } else if (strictMatches >= 3) {
      fitRatio = Math.max(0.78, strictMatches / Math.max(1, overlapCount));
    } else if (frontierEdges >= 6 || orbLocked) {
      // Swept cleanly into a new wall boundary without conflicting overlap — expand room!
      fitRatio = orbLocked ? 0.88 : 0.78;
    }

    const fitScore = Math.round(Math.max(0, Math.min(1, fitRatio)) * 100);
    const accepted = !requireContourFit || fitRatio >= minFitRatio;

    if (accepted && commitIfAccepted) {
      for (let i = 0; i < candidates.length; i++) {
        const c = candidates[i];
        const wx = fm[0] * c.lx + fm[4] * c.ly + fm[8] * c.lz + fm[12];
        const wy = fm[1] * c.lx + fm[5] * c.ly + fm[9] * c.lz + fm[13];
        const wz = fm[2] * c.lx + fm[6] * c.ly + fm[10] * c.lz + fm[14];
        this.upsertContourAnchor(wx, wy, wz, c.edgeType, keyframeId);
      }
    }

    return {
      accepted,
      fitScore,
      isInitialAnchor: false,
      alignedPose,
      matchedCount: strictMatches,
      overlapCount,
      candidateCount: candidates.length,
      anchoredCount: this.contourMemory.size,
    };
  }

  /**
   * Initializes global affine disparity -> (1/Z) mapping with a positive baseline shift
   * so low-disparity walls/corners never blow up into 9m tunnels, while flat walls stay planar.
   */
  calibrateInitialScale(disparity: Float32Array, depthScale: number): { scale: number; shift: number } {
    const samples: number[] = [];
    for (let i = 0; i < disparity.length; i += 4) {
      const v = disparity[i];
      if (Number.isFinite(v) && v > -1e3 && v < 1e6) {
        samples.push(v);
      }
    }
    if (samples.length < 16) {
      this.globalScale = 0.22;
      this.globalShift = 0.14;
      this.hasScale = true;
      return { scale: this.globalScale, shift: this.globalShift };
    }
    samples.sort((a, b) => a - b);
    const dLow = samples[Math.floor(samples.length * 0.05)];
    const dMed = samples[Math.floor(samples.length * 0.5)];
    const dHigh = samples[Math.floor(samples.length * 0.95)];

    const safeDepthScale = Math.max(0.55, depthScale);
    const invZMed = 1 / (2.2 * safeDepthScale);
    const medSpan = Math.max(0.15, dMed - Math.min(0, dLow));
    const propScale = invZMed / medSpan;

    // Damp proportional slope slightly (~0.74x) and ensure a positive baseline shift so
    // dim/low-disparity regions saturate cleanly around 4.8m–5.8m instead of stretching to infinity.
    const maxInvZ = 1 / (0.62 / Math.max(0.65, Math.sqrt(safeDepthScale)));
    const minInvZ = 1 / (5.4 * safeDepthScale);
    const span = Math.max(0.08, dHigh - dLow);
    const spanBoundScale = (maxInvZ - minInvZ) / span;

    let scale = Math.min(propScale * 0.74, spanBoundScale);
    scale = Math.max(1e-4, scale);
    let shift = invZMed - scale * dMed;

    // Guarantee dLow stays within max indoor distance (<= 5.4m * depthScale)
    if (scale * dLow + shift < minInvZ) {
      const denom = Math.max(0.05, dMed - dLow);
      scale = Math.max(1e-4, (invZMed - minInvZ) / denom);
      shift = invZMed - scale * dMed;
    }

    this.globalScale = scale;
    this.globalShift = Math.max(-0.04, Math.min(0.36, shift));
    this.hasScale = true;
    return { scale: this.globalScale, shift: this.globalShift };
  }

  /**
   * Aligns raw Depth Anything V2 disparity (a*D + b = 1/Z) against the already-reconstructed
   * 3D map via occlusion-aware 3x3 Z-buffer projection and weighted Huber IRLS.
   */
  alignDisparityToGrid(
    disparity: Float32Array,
    rgba: Uint8ClampedArray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    grid: SpatialCubeGrid,
    depthScale: number
  ): { scale: number; shift: number; matchedPairs: number } {
    if (!this.hasScale || grid.getCellCount() < 120) {
      const init = this.calibrateInitialScale(disparity, depthScale);
      return { ...init, matchedPairs: 0 };
    }

    const w = intrinsics.width;
    const h = intrinsics.height;
    const len = w * h;
    if (this.mapInvZBuffer.length !== len) {
      this.mapInvZBuffer = new Float32Array(len);
      this.mapColorR = new Float32Array(len);
      this.mapColorG = new Float32Array(len);
      this.mapColorB = new Float32Array(len);
    }
    this.mapInvZBuffer.fill(0);

    poseToMatrix(pose, _mat4);
    _invMat4.copy(_mat4).invert();

    const totalCells = grid.getCellCount();
    const skip = totalCells > 18_000 ? Math.ceil(totalCells / 18_000) : 1;
    let idx = 0;

    for (const cell of grid.getCells()) {
      if (idx++ % skip !== 0) continue;
      _v1.set(cell.x, cell.y, cell.z).applyMatrix4(_invMat4);
      const zForward = -_v1.z;
      if (zForward < 0.35 || zForward > 9.5) continue;

      const u = Math.round(intrinsics.cx + (_v1.x / zForward) * intrinsics.fx);
      const v = Math.round(intrinsics.cy - (_v1.y / zForward) * intrinsics.fy);
      if (u < 2 || u >= w - 2 || v < 2 || v >= h - 2) continue;

      const invZ = 1 / zForward;
      // 3x3 surfel footprint Z-buffer splat so foreground objects properly occlude background walls
      for (let dv = -1; dv <= 1; dv++) {
        const row = (v + dv) * w;
        for (let du = -1; du <= 1; du++) {
          const pIdx = row + u + du;
          if (invZ > this.mapInvZBuffer[pIdx]) {
            this.mapInvZBuffer[pIdx] = invZ;
            this.mapColorR[pIdx] = cell.r;
            this.mapColorG[pIdx] = cell.g;
            this.mapColorB[pIdx] = cell.b;
          }
        }
      }
    }

    const obsD: number[] = [];
    const obsInvZ: number[] = [];
    const baseW: number[] = [];

    for (let y = 3; y < h - 3; y += 2) {
      const row = y * w;
      for (let x = 3; x < w - 3; x += 2) {
        const i = row + x;
        const mapInvZ = this.mapInvZBuffer[i];
        if (mapInvZ <= 0) continue;

        const dVal = disparity[i];
        if (!Number.isFinite(dVal)) continue;

        // Skip unstable silhouette/discontinuity edges during scale-shift regression
        const dispJump = Math.max(
          Math.abs(disparity[i + 2] - disparity[i - 2]),
          Math.abs(disparity[i + 2 * w] - disparity[i - 2 * w])
        );
        if (dispJump > Math.max(0.25, Math.abs(dVal) * 0.16)) continue;

        const i4 = i * 4;
        const r = rgba[i4] / 255;
        const g = rgba[i4 + 1] / 255;
        const b = rgba[i4 + 2] / 255;
        const colorDist = Math.hypot(
          r - this.mapColorR[i],
          g - this.mapColorG[i],
          b - this.mapColorB[i]
        );
        if (colorDist > 0.18) continue;

        obsD.push(dVal);
        obsInvZ.push(mapInvZ);
        baseW.push(1 / (0.05 + colorDist));
      }
    }

    this.mapBufferCount = obsD.length;
    if (obsD.length < 60) {
      return { scale: this.globalScale, shift: this.globalShift, matchedPairs: obsD.length };
    }

    // Check disparity spread so flat single-wall frames don't trade slope `a` against wild intercept `b`
    let sumD = 0;
    for (let k = 0; k < obsD.length; k++) sumD += obsD[k];
    const meanD = sumD / obsD.length;
    let varD = 0;
    for (let k = 0; k < obsD.length; k++) {
      const dd = obsD[k] - meanD;
      varD += dd * dd;
    }
    const relStdD = Math.sqrt(varD / obsD.length) / Math.max(0.1, Math.abs(meanD));

    let a = this.globalScale;
    let b = this.globalShift;

    // 5 iterations of Huber-weighted Ridge IRLS solving invZ = a * D + b anchored cleanly to global prior
    const huberDelta = 0.038;
    const ridgeA = 24.0;
    const ridgeB = relStdD < 0.14 ? 110.0 : 38.0;
    for (let iter = 0; iter < 5; iter++) {
      let sw = ridgeB;
      let sxd = 0;
      let sy = ridgeB * this.globalShift;
      let sxx = ridgeA;
      let sxy = ridgeA * this.globalScale;

      for (let k = 0; k < obsD.length; k++) {
        const res = Math.abs(a * obsD[k] + b - obsInvZ[k]);
        const hw = res <= huberDelta ? 1 : huberDelta / res;
        const wk = baseW[k] * hw;
        sw += wk;
        sxd += wk * obsD[k];
        sy += wk * obsInvZ[k];
        sxx += wk * obsD[k] * obsD[k];
        sxy += wk * obsD[k] * obsInvZ[k];
      }

      const det = sw * sxx - sxd * sxd;
      if (det < 1e-8) break;
      const nextA = (sw * sxy - sxd * sy) / det;
      const nextB = Math.max(-0.04, Math.min(0.36, (sy - nextA * sxd) / sw));
      if (nextA > 1e-4 && nextA < this.globalScale * 1.32 && nextA > this.globalScale * 0.75) {
        a = nextA;
        b = nextB;
      }
    }

    // Damped global scale/shift update anchored against sudden low-overlap distortion
    const blendedScale = this.globalScale * 0.76 + a * 0.24;
    const blendedShift = this.globalShift * 0.76 + b * 0.24;
    if (blendedScale > 1e-4) {
      this.globalScale = blendedScale;
      this.globalShift = Math.max(-0.04, Math.min(0.36, blendedShift));
    }

    return {
      scale: this.globalScale,
      shift: this.globalShift,
      matchedPairs: obsD.length,
    };
  }

  /**
   * Converts aligned disparity into metric depth Z, applies edge-preserving RGB+depth
   * bilateral denoising to remove q8 staircase ripples on flat walls while preserving 90° edges,
   * and computes wide-stencil analytical normals + flying-pixel rejection.
   */
  computeMetricPointmap(
    disparity: Float32Array,
    rgba: Uint8ClampedArray,
    intrinsics: CameraIntrinsics,
    step: number,
    scale: number,
    shift: number,
    outCamPositions: Float32Array,
    outCamNormals: Float32Array,
    outRadius: Float32Array,
    outConfidence: Float32Array,
    outMetricZ: Float32Array
  ): MetricPointmapResult {
    const w = intrinsics.width;
    const h = intrinsics.height;
    const len = w * h;

    if (this.denoisedZScratch.length !== len) {
      this.denoisedZScratch = new Float32Array(len);
    }

    // 1. Convert raw disparity map -> initial metric depth map Z (in meters)
    for (let i = 0; i < len; i++) {
      const invZ = Math.max(0.115, scale * disparity[i] + shift);
      this.denoisedZScratch[i] = Math.max(0.36, Math.min(8.6, 1 / invZ));
    }

    // 1.5. Separable 5-tap RGB+Depth Bilateral Filter eliminates neural quantization waves on flat walls
    // Horizontal pass: denoisedZScratch -> outMetricZ
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        const z0 = this.denoisedZScratch[idx];
        const i4 = idx * 4;
        const r0 = rgba[i4] / 255;
        const g0 = rgba[i4 + 1] / 255;
        const b0 = rgba[i4 + 2] / 255;
        const depthTol2 = Math.max(0.0025, z0 * 0.048 * (z0 * 0.048));

        let sum = z0;
        let wSum = 1;
        for (let k = -2; k <= 2; k++) {
          if (k === 0) continue;
          const nx = x + k;
          if (nx < 0 || nx >= w) continue;
          const nIdx = row + nx;
          const zn = this.denoisedZScratch[nIdx];
          const dz = zn - z0;
          const n4 = nIdx * 4;
          const dr = rgba[n4] / 255 - r0;
          const dg = rgba[n4 + 1] / 255 - g0;
          const db = rgba[n4 + 2] / 255 - b0;
          const dc2 = dr * dr + dg * dg + db * db;
          const wgt = Math.exp(-(k * k) / 4.5 - dc2 / 0.025 - (dz * dz) / depthTol2);
          sum += zn * wgt;
          wSum += wgt;
        }
        outMetricZ[idx] = sum / wSum;
      }
    }

    // Vertical pass: outMetricZ -> denoisedZScratch, then copy cleanly to outMetricZ
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const z0 = outMetricZ[idx];
        const i4 = idx * 4;
        const r0 = rgba[i4] / 255;
        const g0 = rgba[i4 + 1] / 255;
        const b0 = rgba[i4 + 2] / 255;
        const depthTol2 = Math.max(0.0025, z0 * 0.048 * (z0 * 0.048));

        let sum = z0;
        let wSum = 1;
        for (let k = -2; k <= 2; k++) {
          if (k === 0) continue;
          const ny = y + k;
          if (ny < 0 || ny >= h) continue;
          const nIdx = ny * w + x;
          const zn = outMetricZ[nIdx];
          const dz = zn - z0;
          const n4 = nIdx * 4;
          const dr = rgba[n4] / 255 - r0;
          const dg = rgba[n4 + 1] / 255 - g0;
          const db = rgba[n4 + 2] / 255 - b0;
          const dc2 = dr * dr + dg * dg + db * db;
          const wgt = Math.exp(-(k * k) / 4.5 - dc2 / 0.025 - (dz * dz) / depthTol2);
          sum += zn * wgt;
          wSum += wgt;
        }
        this.denoisedZScratch[idx] = sum / wSum;
      }
    }
    outMetricZ.set(this.denoisedZScratch);

    const gridCols = Math.floor(w / step);
    const gridRows = Math.floor(h / step);
    const normalStep = Math.max(step * 2, 4);
    let pCount = 0;
    let validCount = 0;

    for (let gy = 0; gy < gridRows; gy++) {
      const py = gy * step;
      const rowOffset = py * w;
      for (let gx = 0; gx < gridCols; gx++) {
        const px = gx * step;
        const idx = rowOffset + px;
        const Z = outMetricZ[idx];

        // Exact pinhole unprojection in camera coordinates
        const xCam = ((px - intrinsics.cx) / intrinsics.fx) * Z;
        const yCam = -((py - intrinsics.cy) / intrinsics.fy) * Z;
        const zCam = -Z;

        const i3 = pCount * 3;
        outCamPositions[i3] = xCam;
        outCamPositions[i3 + 1] = yCam;
        outCamPositions[i3 + 2] = zCam;

        // Sharp silhouette discontinuity check at local step scale
        const sx0 = Math.max(0, px - step);
        const sx1 = Math.min(w - 1, px + step);
        const sy0 = Math.max(0, py - step);
        const sy1 = Math.min(h - 1, py + step);

        const szL = outMetricZ[py * w + sx0];
        const szR = outMetricZ[py * w + sx1];
        const szU = outMetricZ[sy0 * w + px];
        const szD = outMetricZ[sy1 * w + px];

        const invZDiff = Math.max(0.35, Z);
        const totalSpanJump = Math.max(Math.abs(szR - szL), Math.abs(szD - szU)) / invZDiff;
        const unilateralJump =
          Math.max(
            Math.min(Math.abs(szR - Z), Math.abs(Z - szL)),
            Math.min(Math.abs(szD - Z), Math.abs(Z - szU))
          ) / invZDiff;

        // Wider-baseline tangent stencil for stable low-noise surface normals
        const x0 = Math.max(0, px - normalStep);
        const x1 = Math.min(w - 1, px + normalStep);
        const y0 = Math.max(0, py - normalStep);
        const y1 = Math.min(h - 1, py + normalStep);

        const zL = outMetricZ[py * w + x0];
        const zR = outMetricZ[py * w + x1];
        const zU = outMetricZ[y0 * w + px];
        const zD = outMetricZ[y1 * w + px];

        // Exact 3D tangent vectors across neighboring rays for distortion-free normals
        const pRx = ((x1 - intrinsics.cx) / intrinsics.fx) * zR;
        const pRy = -((py - intrinsics.cy) / intrinsics.fy) * zR;
        const pLx = ((x0 - intrinsics.cx) / intrinsics.fx) * zL;
        const pLy = -((py - intrinsics.cy) / intrinsics.fy) * zL;
        const tx = pRx - pLx;
        const ty = pRy - pLy;
        const tz = -zR - -zL;

        const pUx = ((px - intrinsics.cx) / intrinsics.fx) * zU;
        const pUy = -((y0 - intrinsics.cy) / intrinsics.fy) * zU;
        const pDx = ((px - intrinsics.cx) / intrinsics.fx) * zD;
        const pDy = -((y1 - intrinsics.cy) / intrinsics.fy) * zD;
        const bx = pUx - pDx;
        const by = pUy - pDy;
        const bz = -zU - -zD;

        let nx = ty * bz - tz * by;
        let ny = tz * bx - tx * bz;
        let nz = tx * by - ty * bx;
        const nLen = Math.hypot(nx, ny, nz) || 1;
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;

        // Orient normal to face toward camera origin
        const viewDot = -(nx * xCam + ny * yCam + nz * zCam);
        if (viewDot < 0) {
          nx = -nx;
          ny = -ny;
          nz = -nz;
        }
        const invRayLen = 1 / (Math.hypot(xCam, yCam, zCam) || 1);
        const cosTheta = Math.abs(nx * xCam + ny * yCam + nz * zCam) * invRayLen;

        outCamNormals[i3] = nx;
        outCamNormals[i3 + 1] = ny;
        outCamNormals[i3 + 2] = nz;

        // Perspective surfel radius (~0.72x pixel spacing so overlapping 2DGS disks seal walls cleanly)
        outRadius[pCount] = Math.max(
          0.012,
          Math.min(0.048, (Z / intrinsics.fx) * step * 0.72)
        );

        // Reject dark border vignettes, flying silhouette ribbons, and extreme grazing surfaces
        const i4 = idx * 4;
        const luma = (rgba[i4] + rgba[i4 + 1] + rgba[i4 + 2]) / 765;
        const borderMargin = px < 2 || px >= w - 2 || py < 2 || py >= h - 2;

        if (unilateralJump > 0.048 || totalSpanJump > 0.12 || cosTheta < 0.24 || borderMargin || luma < 0.015) {
          outConfidence[pCount] = 0;
        } else {
          const jumpPenalty = Math.max(0.3, 1 - totalSpanJump * 3.8);
          outConfidence[pCount] = (cosTheta * jumpPenalty) / Math.max(0.45, Z * Z);
          validCount++;
        }

        pCount++;
      }
    }

    return { pointCount: pCount, validCount, gridCols, gridRows };
  }

  /**
   * MUSt3R-inspired Point-to-Plane ICP 6-DoF Pose Registration:
   * Refines camera pose [R | t] against the unified SpatialCubeGrid before fusing,
   * minimizing global double-wall ghosting.
   */
  refinePoseAgainstGrid(
    initialPose: CameraPose,
    camPositions: Float32Array,
    camNormals: Float32Array,
    camConfidence: Float32Array,
    rgba: Uint8ClampedArray,
    gridCols: number,
    gridRows: number,
    step: number,
    frameWidth: number,
    grid: SpatialCubeGrid,
    lockTranslation: boolean
  ): AlignmentResult {
    const scaleState = this.getAffineParams();
    if (grid.getCellCount() < 180) {
      return {
        pose: { ...initialPose },
        scale: scaleState.scale,
        shift: scaleState.shift,
        matchedScalePairs: this.mapBufferCount,
        icpInliers: 0,
        residualCm: 0,
      };
    }

    const total = gridCols * gridRows;
    const sampleStep = Math.max(1, Math.floor(total / 340));
    const searchRadius = Math.max(0.09, grid.getCubeSize() * 2.4);

    const currentPose: CameraPose = { ...initialPose };
    const A = new Float64Array(36);
    const b = new Float64Array(6);
    const delta = new Float64Array(6);

    let bestInliers = 0;
    let bestResidual = 999;
    let finalPose: CameraPose = { ...initialPose };

    for (let iter = 0; iter < 4; iter++) {
      poseToMatrix(currentPose, _mat4);
      const m = _mat4.elements;

      A.fill(0);
      b.fill(0);
      let inliers = 0;
      let errSum = 0;

      for (let i = 0; i < total; i += sampleStep) {
        if (camConfidence[i] <= 0) continue;

        const i3 = i * 3;
        const lx = camPositions[i3];
        const ly = camPositions[i3 + 1];
        const lz = camPositions[i3 + 2];

        const wx = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
        const wy = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
        const wz = m[2] * lx + m[6] * ly + m[10] * lz + m[14];

        const nearest = grid.findNearestCell(wx, wy, wz, searchRadius);
        if (!nearest) continue;

        const nlx = camNormals[i3];
        const nly = camNormals[i3 + 1];
        const nlz = camNormals[i3 + 2];
        const nwx = m[0] * nlx + m[4] * nly + m[8] * nlz;
        const nwy = m[1] * nlx + m[5] * nly + m[9] * nlz;
        const nwz = m[2] * nlx + m[6] * nly + m[10] * nlz;

        const nDot = nwx * nearest.nx + nwy * nearest.ny + nwz * nearest.nz;
        if (nDot < 0.55) continue;

        const gy = Math.floor(i / gridCols);
        const gx = i - gy * gridCols;
        const px = gx * step;
        const py = gy * step;
        const r4 = (py * frameWidth + px) * 4;
        const colDist = Math.hypot(
          rgba[r4] / 255 - nearest.r,
          rgba[r4 + 1] / 255 - nearest.g,
          rgba[r4 + 2] / 255 - nearest.b
        );
        if (colDist > 0.34) continue;

        const dx = wx - nearest.x;
        const dy = wy - nearest.y;
        const dz = wz - nearest.z;
        const nx = nearest.nx;
        const ny = nearest.ny;
        const nz = nearest.nz;
        const r = dx * nx + dy * ny + dz * nz;

        if (Math.abs(r) > searchRadius) continue;

        const rx = wx - currentPose.x;
        const ry = wy - currentPose.y;
        const rz = wz - currentPose.z;

        const j0 = nx;
        const j1 = ny;
        const j2 = nz;
        const j3 = ry * nz - rz * ny;
        const j4 = rz * nx - rx * nz;
        const j5 = rx * ny - ry * nx;

        const weight = nDot * (1 / (0.04 + Math.abs(r)));
        const J = [j0, j1, j2, j3, j4, j5];

        for (let row = 0; row < 6; row++) {
          const jw = J[row] * weight;
          b[row] -= jw * r;
          for (let col = row; col < 6; col++) {
            A[row * 6 + col] += jw * J[col];
          }
        }

        inliers++;
        errSum += Math.abs(r);
      }

      if (inliers < 18) break;
      const meanErr = errSum / inliers;
      if (iter === 0 || meanErr <= bestResidual) {
        bestResidual = meanErr;
        bestInliers = inliers;
        finalPose = { ...currentPose };
      }

      for (let row = 0; row < 6; row++) {
        for (let col = 0; col < row; col++) {
          A[row * 6 + col] = A[col * 6 + row];
        }
      }
      const transReg = lockTranslation ? 1e6 : 46.0;
      const rotReg = 28.0;
      A[0] += transReg;
      A[7] += transReg;
      A[14] += transReg;
      A[21] += rotReg;
      A[28] += rotReg;
      A[35] += rotReg;

      if (!solveSymmetric6x6(A, b, delta)) break;

      const tNorm = Math.hypot(delta[0], delta[1], delta[2]);
      const rNorm = Math.hypot(delta[3], delta[4], delta[5]);
      if (tNorm > 0.1 || rNorm > 0.06) break;

      if (!lockTranslation) {
        currentPose.x += delta[0] * 0.45;
        currentPose.y += delta[1] * 0.45;
        currentPose.z += delta[2] * 0.45;
      }
      currentPose.pitch = Math.max(-0.85, Math.min(0.85, currentPose.pitch + delta[3] * 0.45));
      currentPose.yaw += delta[4] * 0.45;
      currentPose.roll = Math.max(-0.45, Math.min(0.45, currentPose.roll + delta[5] * 0.45));
    }

    return {
      pose: finalPose,
      scale: scaleState.scale,
      shift: scaleState.shift,
      matchedScalePairs: this.mapBufferCount,
      icpInliers: bestInliers,
      residualCm: bestInliers > 0 ? Number((bestResidual * 100).toFixed(2)) : 0,
    };
  }
}
