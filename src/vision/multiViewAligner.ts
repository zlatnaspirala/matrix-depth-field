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
  verticalFovDeg = 56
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

/**
 * Multi-View Neural Reconstruction Aligner combining:
 * 1. Depth-Anything-V2 affine disparity scale-shift alignment (1/Z = a*D + b)
 * 2. OpenMVS / AliceVision silhouette flying-pixel & grazing-angle filtering
 * 3. MUSt3R-inspired Point-to-Plane ICP 6-DoF registration against unified 3D cube map
 */
export class MultiViewAligner {
  private hasScale = false;
  private globalScale = 0.9;
  private globalShift = 0.2;

  // Scratch sparse Z-buffer projected from existing 3D cube map
  private mapInvZBuffer = new Float32Array(192 * 144);
  private mapColorR = new Float32Array(192 * 144);
  private mapColorG = new Float32Array(192 * 144);
  private mapColorB = new Float32Array(192 * 144);
  private mapBufferCount = 0;

  reset(): void {
    this.hasScale = false;
    this.globalScale = 0.9;
    this.globalShift = 0.2;
  }

  getAffineParams(): { scale: number; shift: number; calibrated: boolean } {
    return {
      scale: this.globalScale,
      shift: this.globalShift,
      calibrated: this.hasScale,
    };
  }

  /**
   * Initializes global affine disparity->(1/Z) mapping on the first keyframe
   * using robust 4%..96% disparity quantiles mapped onto physical indoor scale.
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
      this.globalScale = 0.9;
      this.globalShift = 0.2;
      this.hasScale = true;
      return { scale: this.globalScale, shift: this.globalShift };
    }
    samples.sort((a, b) => a - b);
    const dLow = samples[Math.floor(samples.length * 0.04)];
    const dHigh = samples[Math.floor(samples.length * 0.96)];
    const dSpan = Math.max(0.05, dHigh - dLow);

    // Map dLow (far) -> Z ≈ 4.3m * depthScale, dHigh (near) -> Z ≈ 0.85m / sqrt(depthScale)
    const invZFar = 1 / (4.3 * Math.max(0.6, depthScale));
    const invZNear = 1 / (0.85 / Math.max(0.7, Math.sqrt(depthScale)));

    const scale = (invZNear - invZFar) / dSpan;
    const shift = invZFar - scale * dLow;

    this.globalScale = scale;
    this.globalShift = shift;
    this.hasScale = true;
    return { scale, shift };
  }

  /**
   * Aligns raw Depth Anything V2 disparity (a*D + b = 1/Z) against the already-reconstructed
   * 3D map via weighted Huber IRLS so every keyframe locks into the exact same metric scale.
   */
  alignDisparityToGrid(
    disparity: Float32Array,
    rgba: Uint8ClampedArray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    grid: SpatialCubeGrid,
    depthScale: number
  ): { scale: number; shift: number; matchedPairs: number } {
    if (!this.hasScale || grid.getCellCount() < 180) {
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
      if (zForward < 0.35 || zForward > 7.5) continue;

      const u = Math.round(intrinsics.cx + (_v1.x / zForward) * intrinsics.fx);
      const v = Math.round(intrinsics.cy - (_v1.y / zForward) * intrinsics.fy);
      if (u < 2 || u >= w - 2 || v < 2 || v >= h - 2) continue;

      const invZ = 1 / zForward;
      const pIdx = v * w + u;
      if (invZ > this.mapInvZBuffer[pIdx]) {
        this.mapInvZBuffer[pIdx] = invZ;
        this.mapColorR[pIdx] = cell.r;
        this.mapColorG[pIdx] = cell.g;
        this.mapColorB[pIdx] = cell.b;
      }
    }

    const obsD: number[] = [];
    const obsInvZ: number[] = [];
    const baseW: number[] = [];

    for (let y = 2; y < h - 2; y += 2) {
      const row = y * w;
      for (let x = 2; x < w - 2; x += 2) {
        const i = row + x;
        const mapInvZ = this.mapInvZBuffer[i];
        if (mapInvZ <= 0) continue;

        const i4 = i * 4;
        const r = rgba[i4] / 255;
        const g = rgba[i4 + 1] / 255;
        const b = rgba[i4 + 2] / 255;
        const colorDist = Math.hypot(
          r - this.mapColorR[i],
          g - this.mapColorG[i],
          b - this.mapColorB[i]
        );
        if (colorDist > 0.28) continue;

        const dVal = disparity[i];
        if (!Number.isFinite(dVal)) continue;

        obsD.push(dVal);
        obsInvZ.push(mapInvZ);
        baseW.push(1 / (0.08 + colorDist));
      }
    }

    this.mapBufferCount = obsD.length;
    if (obsD.length < 40) {
      return { scale: this.globalScale, shift: this.globalShift, matchedPairs: obsD.length };
    }

    let a = this.globalScale;
    let b = this.globalShift;

    // 5 iterations of Huber-weighted IRLS solving invZ = a * D + b
    const huberDelta = 0.08;
    for (let iter = 0; iter < 5; iter++) {
      let sw = 0;
      let sxd = 0;
      let sy = 0;
      let sxx = 0;
      let sxy = 0;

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
      const nextB = (sy - nextA * sxd) / sw;
      if (nextA > 0.02 && nextA < this.globalScale * 3.5 && nextA > this.globalScale * 0.25) {
        a = nextA;
        b = nextB;
      }
    }

    // Clamp smoothing against sudden jumps when turning onto low-overlap areas
    const blendedScale = this.globalScale * 0.35 + a * 0.65;
    const blendedShift = this.globalShift * 0.35 + b * 0.65;
    if (blendedScale > 0.02) {
      this.globalScale = blendedScale;
      this.globalShift = blendedShift;
    }

    return {
      scale: this.globalScale,
      shift: this.globalShift,
      matchedPairs: obsD.length,
    };
  }

  /**
   * Converts aligned disparity into metric depth Z, exact camera-space surface points,
   * analytical normals, perspective surfel radii, and OpenMVS-style flying-pixel rejection.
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

    // 1. Convert full disparity map -> metric depth map Z (in meters)
    for (let i = 0; i < w * h; i++) {
      const invZ = Math.max(0.135, scale * disparity[i] + shift);
      outMetricZ[i] = Math.max(0.36, Math.min(7.2, 1 / invZ));
    }

    const gridCols = Math.floor(w / step);
    const gridRows = Math.floor(h / step);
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

        // OpenMVS silhouette / flying-pixel discontinuity check
        const x0 = Math.max(0, px - step);
        const x1 = Math.min(w - 1, px + step);
        const y0 = Math.max(0, py - step);
        const y1 = Math.min(h - 1, py + step);

        const zL = outMetricZ[py * w + x0];
        const zR = outMetricZ[py * w + x1];
        const zU = outMetricZ[y0 * w + px];
        const zD = outMetricZ[y1 * w + px];

        const relJump = Math.max(Math.abs(zR - zL), Math.abs(zD - zU)) / Math.max(0.35, Z);

        // Compute exact 3D tangent vectors for analytical surface normal
        const pRx = ((x1 - intrinsics.cx) / intrinsics.fx) * zR;
        const pLx = ((x0 - intrinsics.cx) / intrinsics.fx) * zL;
        const tx = pRx - pLx;
        const ty = 0;
        const tz = -zR - -zL;

        const pUy = -((y0 - intrinsics.cy) / intrinsics.fy) * zU;
        const pDy = -((y1 - intrinsics.cy) / intrinsics.fy) * zD;
        const bx = 0;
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

        // Perspective surfel radius proportional to pixel footprint in 3D space
        outRadius[pCount] = Math.max(
          0.014,
          Math.min(0.068, (Z / intrinsics.fx) * step * 1.22)
        );

        // Reject dark border vignettes, flying silhouette pixels, and shallow grazing stretches
        const i4 = idx * 4;
        const luma = (rgba[i4] + rgba[i4 + 1] + rgba[i4 + 2]) / 765;
        const borderMargin = px < 2 || px >= w - 2 || py < 2 || py >= h - 2;

        if (relJump > 0.115 || cosTheta < 0.2 || borderMargin || luma < 0.015) {
          outConfidence[pCount] = 0;
        } else {
          const jumpPenalty = Math.max(0.25, 1 - relJump * 5.5);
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
    if (grid.getCellCount() < 280) {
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

        // Transform camera-space point to current world estimate
        const wx = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
        const wy = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
        const wz = m[2] * lx + m[6] * ly + m[10] * lz + m[14];

        const nearest = grid.findNearestCell(wx, wy, wz, searchRadius);
        if (!nearest) continue;

        // Rotate camera normal to world space & check geometric compatibility
        const nlx = camNormals[i3];
        const nly = camNormals[i3 + 1];
        const nlz = camNormals[i3 + 2];
        const nwx = m[0] * nlx + m[4] * nly + m[8] * nlz;
        const nwy = m[1] * nlx + m[5] * nly + m[9] * nlz;
        const nwz = m[2] * nlx + m[6] * nly + m[10] * nlz;

        const nDot = nwx * nearest.nx + nwy * nearest.ny + nwz * nearest.nz;
        if (nDot < 0.55) continue;

        // Check photometric compatibility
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

        // Point-to-plane residual r = (P_w - Q_w) · N_q
        const dx = wx - nearest.x;
        const dy = wy - nearest.y;
        const dz = wz - nearest.z;
        const nx = nearest.nx;
        const ny = nearest.ny;
        const nz = nearest.nz;
        const r = dx * nx + dy * ny + dz * nz;

        if (Math.abs(r) > searchRadius) continue;

        // Relative coordinates around camera center for linearized rotation cross product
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

      // Mirror symmetric upper triangle + Tikhonov damping anchored to odometry/gyro prior
      for (let row = 0; row < 6; row++) {
        for (let col = 0; col < row; col++) {
          A[row * 6 + col] = A[col * 6 + row];
        }
      }
      const transReg = lockTranslation ? 1e6 : 28.0;
      const rotReg = 16.0;
      A[0] += transReg;
      A[7] += transReg;
      A[14] += transReg;
      A[21] += rotReg;
      A[28] += rotReg;
      A[35] += rotReg;

      if (!solveSymmetric6x6(A, b, delta)) break;

      const tNorm = Math.hypot(delta[0], delta[1], delta[2]);
      const rNorm = Math.hypot(delta[3], delta[4], delta[5]);
      if (tNorm > 0.16 || rNorm > 0.085) break;

      if (!lockTranslation) {
        currentPose.x += delta[0] * 0.65;
        currentPose.y += delta[1] * 0.65;
        currentPose.z += delta[2] * 0.65;
      }
      // Small-angle SO(3) incremental update mapped onto pitch (x), yaw (y), roll (z)
      currentPose.pitch = Math.max(-0.85, Math.min(0.85, currentPose.pitch + delta[3] * 0.65));
      currentPose.yaw += delta[4] * 0.65;
      currentPose.roll = Math.max(-0.45, Math.min(0.45, currentPose.roll + delta[5] * 0.65));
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
