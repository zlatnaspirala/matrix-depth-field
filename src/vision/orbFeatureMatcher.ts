import * as THREE from 'three';
import jsfeat from 'jsfeat';
import { Matrix, SingularValueDecomposition } from 'ml-matrix';
import type { CameraIntrinsics, CameraPose } from '../types/scanner';
import { poseToMatrix } from './multiViewAligner';

const MAX_ORB_KEYPOINTS = 220;
const MAX_ORB_KEYFRAMES = 48;
const ORB_DESC_BYTES = 32; // 256-bit binary descriptor

const _mat4 = new THREE.Matrix4();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');

// Precomputed 8-bit popcount lookup table for fast 256-bit Hamming distance matching
const POPCOUNT_8 = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  let v = i;
  let c = 0;
  while (v !== 0) {
    c += v & 1;
    v >>>= 1;
  }
  POPCOUNT_8[i] = c;
}

function wrapAngleRad(a: number): number {
  let out = a;
  while (out > Math.PI) out -= Math.PI * 2;
  while (out < -Math.PI) out += Math.PI * 2;
  return out;
}

/**
 * Computes ORB intensity-centroid patch orientation angle on radius 15
 * matching OpenCV/JSFeat rotated BRIEF assumptions.
 */
function computeIcAngle(gray: Uint8Array, width: number, x: number, y: number): number {
  const halfK = 15;
  let m01 = 0;
  let m10 = 0;

  // Horizontal central chord (v = 0)
  const centerRow = y * width;
  for (let u = -halfK; u <= halfK; u++) {
    m10 += u * gray[centerRow + x + u];
  }

  for (let v = 1; v <= halfK; v++) {
    let vSum = 0;
    const uMax = Math.floor(Math.sqrt(halfK * halfK - v * v));
    const rowTop = (y - v) * width;
    const rowBot = (y + v) * width;
    for (let u = -uMax; u <= uMax; u++) {
      const top = gray[rowTop + x + u];
      const bot = gray[rowBot + x + u];
      vSum += bot - top;
      m10 += u * (bot + top);
    }
    m01 += v * vSum;
  }

  return Math.atan2(m01, m10);
}

export interface OrbFeature3D {
  u: number;
  v: number;
  camX: number;
  camY: number;
  camZ: number;
  rayX: number;
  rayY: number;
  rayZ: number;
  descriptor: Uint8Array; // 32 bytes (256-bit ORB descriptor)
}

interface OrbKeyframe {
  id: number;
  pose: CameraPose;
  worldX: Float32Array;
  worldY: Float32Array;
  worldZ: Float32Array;
  rayWorldX: Float32Array;
  rayWorldY: Float32Array;
  rayWorldZ: Float32Array;
  descriptors: Uint8Array; // packed N * 32 bytes
  count: number;
}

export interface OrbRegistrationResult {
  matched: boolean;
  alignedPose: CameraPose;
  inliers: number;
  residualCm: number;
  loopClosed: boolean;
}

interface CorrPair {
  px: number;
  py: number;
  pz: number;
  qx: number;
  qy: number;
  qz: number;
  rx: number;
  ry: number;
  rz: number;
  rwx: number;
  rwy: number;
  rwz: number;
}

/**
 * Solves exact 3D-3D rigid Kabsch / Orthogonal Procrustes transform [R | t]
 * mapping camera points P -> world points Q using ml-matrix SVD.
 */
function solveKabschSVD(
  pairs: CorrPair[],
  indices?: number[]
): { R: number[]; tx: number; ty: number; tz: number } | null {
  const n = indices ? indices.length : pairs.length;
  if (n < 3) return null;

  let pcx = 0;
  let pcy = 0;
  let pcz = 0;
  let qcx = 0;
  let qcy = 0;
  let qcz = 0;

  for (let i = 0; i < n; i++) {
    const p = pairs[indices ? indices[i] : i];
    pcx += p.px;
    pcy += p.py;
    pcz += p.pz;
    qcx += p.qx;
    qcy += p.qy;
    qcz += p.qz;
  }
  const invN = 1 / n;
  pcx *= invN;
  pcy *= invN;
  pcz *= invN;
  qcx *= invN;
  qcy *= invN;
  qcz *= invN;

  // Cross-covariance H = sum (p_i - p_c) * (q_i - q_c)^T
  let h00 = 0,
    h01 = 0,
    h02 = 0;
  let h10 = 0,
    h11 = 0,
    h12 = 0;
  let h20 = 0,
    h21 = 0,
    h22 = 0;

  for (let i = 0; i < n; i++) {
    const p = pairs[indices ? indices[i] : i];
    const x = p.px - pcx;
    const y = p.py - pcy;
    const z = p.pz - pcz;
    const u = p.qx - qcx;
    const v = p.qy - qcy;
    const w = p.qz - qcz;

    h00 += x * u;
    h01 += x * v;
    h02 += x * w;
    h10 += y * u;
    h11 += y * v;
    h12 += y * w;
    h20 += z * u;
    h21 += z * v;
    h22 += z * w;
  }

  const H = new Matrix([
    [h00, h01, h02],
    [h10, h11, h12],
    [h20, h21, h22],
  ]);

  const svd = new SingularValueDecomposition(H);
  const U = svd.leftSingularVectors;
  const V = svd.rightSingularVectors;
  const Ut = U.transpose();
  let Rmat = V.mmul(Ut);

  // Guard against improper rotation (det(R) = -1 reflection)
  const det =
    Rmat.get(0, 0) * (Rmat.get(1, 1) * Rmat.get(2, 2) - Rmat.get(1, 2) * Rmat.get(2, 1)) -
    Rmat.get(0, 1) * (Rmat.get(1, 0) * Rmat.get(2, 2) - Rmat.get(1, 2) * Rmat.get(2, 0)) +
    Rmat.get(0, 2) * (Rmat.get(1, 0) * Rmat.get(2, 1) - Rmat.get(1, 1) * Rmat.get(2, 0));

  if (det < 0) {
    const Vfix = V.clone();
    Vfix.set(0, 2, -Vfix.get(0, 2));
    Vfix.set(1, 2, -Vfix.get(1, 2));
    Vfix.set(2, 2, -Vfix.get(2, 2));
    Rmat = Vfix.mmul(Ut);
  }

  const R = [
    Rmat.get(0, 0),
    Rmat.get(0, 1),
    Rmat.get(0, 2),
    Rmat.get(1, 0),
    Rmat.get(1, 1),
    Rmat.get(1, 2),
    Rmat.get(2, 0),
    Rmat.get(2, 1),
    Rmat.get(2, 2),
  ];

  const tx = qcx - (R[0] * pcx + R[1] * pcy + R[2] * pcz);
  const ty = qcy - (R[3] * pcx + R[4] * pcy + R[5] * pcz);
  const tz = qcz - (R[6] * pcx + R[7] * pcy + R[8] * pcz);

  if (!Number.isFinite(tx) || !Number.isFinite(ty) || !Number.isFinite(tz)) {
    return null;
  }

  return { R, tx, ty, tz };
}

/**
 * Scale-invariant unit bearing-ray Kabsch SVD solver:
 * Estimates exact pure 3D rotation R mapping camera unit rays -> world unit rays
 * via ml-matrix SVD, immune to monocular depth scale shifts between walls.
 */
function solveBearingRotationSVD(
  pairs: CorrPair[],
  indices?: number[]
): number[] | null {
  const n = indices ? indices.length : pairs.length;
  if (n < 3) return null;

  let h00 = 0,
    h01 = 0,
    h02 = 0;
  let h10 = 0,
    h11 = 0,
    h12 = 0;
  let h20 = 0,
    h21 = 0,
    h22 = 0;

  for (let i = 0; i < n; i++) {
    const p = pairs[indices ? indices[i] : i];
    h00 += p.rx * p.rwx;
    h01 += p.rx * p.rwy;
    h02 += p.rx * p.rwz;
    h10 += p.ry * p.rwx;
    h11 += p.ry * p.rwy;
    h12 += p.ry * p.rwz;
    h20 += p.rz * p.rwx;
    h21 += p.rz * p.rwy;
    h22 += p.rz * p.rwz;
  }

  const H = new Matrix([
    [h00, h01, h02],
    [h10, h11, h12],
    [h20, h21, h22],
  ]);

  const svd = new SingularValueDecomposition(H);
  const U = svd.leftSingularVectors;
  const V = svd.rightSingularVectors;
  const Ut = U.transpose();
  let Rmat = V.mmul(Ut);

  const det =
    Rmat.get(0, 0) * (Rmat.get(1, 1) * Rmat.get(2, 2) - Rmat.get(1, 2) * Rmat.get(2, 1)) -
    Rmat.get(0, 1) * (Rmat.get(1, 0) * Rmat.get(2, 2) - Rmat.get(1, 2) * Rmat.get(2, 0)) +
    Rmat.get(0, 2) * (Rmat.get(1, 0) * Rmat.get(2, 1) - Rmat.get(1, 1) * Rmat.get(2, 0));

  if (det < 0) {
    const Vfix = V.clone();
    Vfix.set(0, 2, -Vfix.get(0, 2));
    Vfix.set(1, 2, -Vfix.get(1, 2));
    Vfix.set(2, 2, -Vfix.get(2, 2));
    Rmat = Vfix.mmul(Ut);
  }

  const R = [
    Rmat.get(0, 0),
    Rmat.get(0, 1),
    Rmat.get(0, 2),
    Rmat.get(1, 0),
    Rmat.get(1, 1),
    Rmat.get(1, 2),
    Rmat.get(2, 0),
    Rmat.get(2, 1),
    Rmat.get(2, 2),
  ];

  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(R[i])) return null;
  }
  return R;
}

/**
 * Open-source ORB Visual SLAM & Loop-Closure Registrator
 * Built on MIT `jsfeat` (FAST corners + rotated 256-bit ORB descriptors)
 * and MIT `ml-matrix` (SVD Kabsch 3D-3D RANSAC pose estimation).
 */
export class OrbFeatureMatcher {
  private keyframes: OrbKeyframe[] = [];
  private grayMat: jsfeat.matrix_t | null = null;
  private blurredMat: jsfeat.matrix_t | null = null;
  private descMat: jsfeat.matrix_t | null = null;
  private cornerPool: jsfeat.keypoint_t[] = [];
  private rngState = 0x9e3779b9;

  clear(): void {
    this.keyframes = [];
  }

  getKeyframeCount(): number {
    return this.keyframes.length;
  }

  private nextRandInt(max: number): number {
    // Deterministic fast xorshift32 for reproducible RANSAC sampling
    let x = this.rngState | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x;
    return Math.abs(x) % max;
  }

  private ensureScratch(width: number, height: number): void {
    const pixels = width * height;
    if (!this.grayMat || this.grayMat.cols !== width || this.grayMat.rows !== height) {
      this.grayMat = new jsfeat.matrix_t(width, height, jsfeat.U8_t | jsfeat.C1_t);
      this.blurredMat = new jsfeat.matrix_t(width, height, jsfeat.U8_t | jsfeat.C1_t);
    }
    if (!this.descMat) {
      this.descMat = new jsfeat.matrix_t(
        ORB_DESC_BYTES,
        MAX_ORB_KEYPOINTS,
        jsfeat.U8_t | jsfeat.C1_t
      );
    }
    if (this.cornerPool.length < pixels) {
      const start = this.cornerPool.length;
      this.cornerPool.length = pixels;
      for (let i = start; i < pixels; i++) {
        this.cornerPool[i] = new jsfeat.keypoint_t(0, 0, 0, 0, 0);
      }
    }
  }

  extractOrbFeatures(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    metricZ: Float32Array,
    intrinsics: CameraIntrinsics
  ): OrbFeature3D[] {
    if (width < 48 || height < 48) return [];
    this.ensureScratch(width, height);

    const gray = this.grayMat!;
    const blurred = this.blurredMat!;
    const descMat = this.descMat!;

    jsfeat.imgproc.grayscale(rgba, width, height, gray, jsfeat.COLOR_RGBA2GRAY);
    jsfeat.imgproc.gaussian_blur(gray, blurred, 5, 1.1);

    const border = 18;
    jsfeat.fast_corners.set_threshold(14);
    let count = jsfeat.fast_corners.detect(gray, this.cornerPool, border);

    // Lower FAST threshold automatically on dim/flat painted interior walls
    if (count < 28) {
      jsfeat.fast_corners.set_threshold(8);
      count = jsfeat.fast_corners.detect(gray, this.cornerPool, border);
    }
    if (count <= 0) return [];

    // Collect candidates with valid metric depth & smooth neighborhoods
    const validCandidates: { idx: number; score: number; x: number; y: number; z: number }[] = [];
    for (let i = 0; i < count; i++) {
      const kp = this.cornerPool[i];
      const x = Math.round(kp.x);
      const y = Math.round(kp.y);
      if (x < border || x >= width - border || y < border || y >= height - border) continue;

      const pIdx = y * width + x;
      const Z = metricZ[pIdx];
      if (!Number.isFinite(Z) || Z < 0.38 || Z > 9.4) continue;

      const zL = metricZ[pIdx - 2];
      const zR = metricZ[pIdx + 2];
      const zU = metricZ[pIdx - 2 * width];
      const zD = metricZ[pIdx + 2 * width];
      const jump = Math.max(Math.abs(zR - zL), Math.abs(zD - zU)) / Z;
      if (jump > 0.14) continue;

      validCandidates.push({ idx: i, score: kp.score, x, y, z: Z });
    }

    if (validCandidates.length === 0) return [];
    validCandidates.sort((a, b) => b.score - a.score);

    // Spatially distributed NMS so ORB corners span multiple walls instead of one poster/lamp
    const selectedKps: jsfeat.keypoint_t[] = [];
    const selectedMeta: { x: number; y: number; z: number }[] = [];
    const grayBytes = gray.data as Uint8Array;

    for (let i = 0; i < validCandidates.length && selectedKps.length < MAX_ORB_KEYPOINTS; i++) {
      const cand = validCandidates[i];
      let tooClose = false;
      for (let j = 0; j < selectedMeta.length; j++) {
        const dx = cand.x - selectedMeta[j].x;
        const dy = cand.y - selectedMeta[j].y;
        if (dx * dx + dy * dy < 36) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      const srcKp = this.cornerPool[cand.idx];
      const angle = computeIcAngle(grayBytes, width, cand.x, cand.y);
      selectedKps.push(new jsfeat.keypoint_t(cand.x, cand.y, srcKp.score, 0, angle));
      selectedMeta.push({ x: cand.x, y: cand.y, z: cand.z });
    }

    if (selectedKps.length === 0) return [];
    jsfeat.orb.describe(blurred, selectedKps, selectedKps.length, descMat);

    const descBytes = descMat.data as Uint8Array;
    const features: OrbFeature3D[] = [];
    for (let i = 0; i < selectedKps.length; i++) {
      const m = selectedMeta[i];
      const Z = m.z;
      const offset = i * ORB_DESC_BYTES;
      const descriptor = new Uint8Array(ORB_DESC_BYTES);
      descriptor.set(descBytes.subarray(offset, offset + ORB_DESC_BYTES));

      const camX = ((m.x - intrinsics.cx) / intrinsics.fx) * Z;
      const camY = -((m.y - intrinsics.cy) / intrinsics.fy) * Z;
      const camZ = -Z;
      const rLen = Math.hypot(camX, camY, camZ) || 1;

      features.push({
        u: m.x,
        v: m.y,
        camX,
        camY,
        camZ,
        rayX: camX / rLen,
        rayY: camY / rLen,
        rayZ: camZ / rLen,
        descriptor,
      });
    }

    return features;
  }

  /**
   * Matches current frame ORB descriptors against recent & loop-closure keyframes
   * and computes 6-DoF [R | t] via 140-iteration RANSAC + ml-matrix SVD Kabsch.
   */
  registerWithORB(
    initialPose: CameraPose,
    features: OrbFeature3D[],
    lockTranslation: boolean
  ): OrbRegistrationResult {
    if (this.keyframes.length === 0 || features.length < 8) {
      return {
        matched: false,
        alignedPose: { ...initialPose },
        inliers: 0,
        residualCm: 0,
        loopClosed: false,
      };
    }

    // Select candidate keyframes: last 3 temporal neighbors + up to 3 angular/loop-closure keyframes
    const candidateIndices = new Set<number>();
    const nKfs = this.keyframes.length;
    if (nKfs >= 1) candidateIndices.add(nKfs - 1);
    if (nKfs >= 2) candidateIndices.add(nKfs - 2);
    if (nKfs >= 3) candidateIndices.add(nKfs - 3);

    const angularRanked: { idx: number; diff: number; isLoop: boolean }[] = [];
    for (let i = 0; i < nKfs - 3; i++) {
      const kf = this.keyframes[i];
      const dYaw = Math.abs(wrapAngleRad(initialPose.yaw - kf.pose.yaw));
      const dPitch = Math.abs(initialPose.pitch - kf.pose.pitch);
      const angDiff = dYaw + dPitch * 0.5;
      if (angDiff < 1.45) {
        angularRanked.push({ idx: i, diff: angDiff, isLoop: i <= Math.max(1, nKfs - 6) });
      }
    }
    angularRanked.sort((a, b) => a.diff - b.diff);
    for (let i = 0; i < Math.min(3, angularRanked.length); i++) {
      candidateIndices.add(angularRanked[i].idx);
    }

    // Per-keyframe Lowe-ratio Hamming matching so overlapping neighboring keyframes
    // observing the same corner never suppress each other's valid matches!
    const pairs: CorrPair[] = [];
    let matchedEarlyLoopKf = false;

    for (let fi = 0; fi < features.length; fi++) {
      const f = features[fi];
      const dA = f.descriptor;

      let chosenDist = 256;
      let chosenRatio = 1.0;
      let chosenKf: OrbKeyframe | null = null;
      let chosenIdxInKf = -1;
      let chosenKfIsLoop = false;

      for (const kfIdx of candidateIndices) {
        const kf = this.keyframes[kfIdx];
        if (kf.count < 2) continue;
        const kfDescs = kf.descriptors;
        const isLoopKf = kfIdx <= Math.max(0, nKfs - 6);

        let kfBest = 256;
        let kfSecond = 256;
        let kfBestIdx = -1;

        for (let kj = 0; kj < kf.count; kj++) {
          const base = kj * ORB_DESC_BYTES;
          let dist = 0;
          for (let b = 0; b < ORB_DESC_BYTES; b++) {
            dist += POPCOUNT_8[dA[b] ^ kfDescs[base + b]];
            if (dist >= kfSecond) break;
          }
          if (dist < kfBest) {
            kfSecond = kfBest;
            kfBest = dist;
            kfBestIdx = kj;
          } else if (dist < kfSecond) {
            kfSecond = dist;
          }
        }

        if (kfBestIdx >= 0 && kfBest <= 64 && (kfBest < kfSecond * 0.80 || kfBest <= 34)) {
          if (kfBest < chosenDist) {
            chosenDist = kfBest;
            chosenRatio = kfBest / Math.max(1, kfSecond);
            chosenKf = kf;
            chosenIdxInKf = kfBestIdx;
            chosenKfIsLoop = isLoopKf;
          }
        }
      }

      if (chosenKf && chosenIdxInKf >= 0 && (chosenRatio < 0.80 || chosenDist <= 34)) {
        pairs.push({
          px: f.camX,
          py: f.camY,
          pz: f.camZ,
          qx: chosenKf.worldX[chosenIdxInKf],
          qy: chosenKf.worldY[chosenIdxInKf],
          qz: chosenKf.worldZ[chosenIdxInKf],
          rx: f.rayX,
          ry: f.rayY,
          rz: f.rayZ,
          rwx: chosenKf.rayWorldX[chosenIdxInKf],
          rwy: chosenKf.rayWorldY[chosenIdxInKf],
          rwz: chosenKf.rayWorldZ[chosenIdxInKf],
        });
        if (chosenKfIsLoop) matchedEarlyLoopKf = true;
      }
    }

    if (pairs.length < 6) {
      return {
        matched: false,
        alignedPose: { ...initialPose },
        inliers: 0,
        residualCm: 0,
        loopClosed: false,
      };
    }

    // 140-iteration RANSAC:
    // Use scale-invariant spherical bearing rays in room-pan mode (immune to Wall1->Wall2 depth scale shifts),
    // and full 3D-3D rigid Kabsch when orbiting around an object.
    const cosAngleThresh = Math.cos((3.2 * Math.PI) / 180); // ~0.9984
    const inlierThresh = 0.30;
    const inlierThresh2 = inlierThresh * inlierThresh;
    let bestInliers: number[] = [];
    let bestErrSum = Infinity;

    const iterations = Math.min(140, pairs.length * 4);
    for (let iter = 0; iter < iterations; iter++) {
      const i0 = this.nextRandInt(pairs.length);
      const i1 = this.nextRandInt(pairs.length);
      const i2 = this.nextRandInt(pairs.length);
      if (i0 === i1 || i1 === i2 || i0 === i2) continue;

      const p0 = pairs[i0];
      const p1 = pairs[i1];
      const p2 = pairs[i2];

      if (lockTranslation) {
        // Ensure non-collinear wide angular baseline between rays
        const dot01 = p0.rx * p1.rx + p0.ry * p1.ry + p0.rz * p1.rz;
        const dot02 = p0.rx * p2.rx + p0.ry * p2.ry + p0.rz * p2.rz;
        if (dot01 > 0.994 || dot02 > 0.994) continue;

        const R = solveBearingRotationSVD(pairs, [i0, i1, i2]);
        if (!R) continue;

        const inliers: number[] = [];
        let errSum = 0;
        for (let k = 0; k < pairs.length; k++) {
          const pt = pairs[k];
          const wx = R[0] * pt.rx + R[1] * pt.ry + R[2] * pt.rz;
          const wy = R[3] * pt.rx + R[4] * pt.ry + R[5] * pt.rz;
          const wz = R[6] * pt.rx + R[7] * pt.ry + R[8] * pt.rz;
          const dot = wx * pt.rwx + wy * pt.rwy + wz * pt.rwz;
          if (dot >= cosAngleThresh) {
            inliers.push(k);
            errSum += Math.max(0, 1 - dot);
          }
        }
        if (
          inliers.length > bestInliers.length ||
          (inliers.length === bestInliers.length && errSum < bestErrSum)
        ) {
          bestInliers = inliers;
          bestErrSum = errSum;
        }
      } else {
        const d01 = (p0.px - p1.px) ** 2 + (p0.py - p1.py) ** 2 + (p0.pz - p1.pz) ** 2;
        const d02 = (p0.px - p2.px) ** 2 + (p0.py - p2.py) ** 2 + (p0.pz - p2.pz) ** 2;
        if (d01 < 0.04 || d02 < 0.04) continue;

        const model = solveKabschSVD(pairs, [i0, i1, i2]);
        if (!model) continue;

        const { R, tx, ty, tz } = model;
        const inliers: number[] = [];
        let errSum = 0;

        for (let k = 0; k < pairs.length; k++) {
          const pt = pairs[k];
          const rx = R[0] * pt.px + R[1] * pt.py + R[2] * pt.pz + tx - pt.qx;
          const ry = R[3] * pt.px + R[4] * pt.py + R[5] * pt.pz + ty - pt.qy;
          const rz = R[6] * pt.px + R[7] * pt.py + R[8] * pt.pz + tz - pt.qz;
          const e2 = rx * rx + ry * ry + rz * rz;
          if (e2 <= inlierThresh2) {
            inliers.push(k);
            errSum += Math.sqrt(e2);
          }
        }

        if (
          inliers.length > bestInliers.length ||
          (inliers.length === bestInliers.length && errSum < bestErrSum)
        ) {
          bestInliers = inliers;
          bestErrSum = errSum;
        }
      }
    }

    if (bestInliers.length < 6) {
      return {
        matched: false,
        alignedPose: { ...initialPose },
        inliers: bestInliers.length,
        residualCm: 0,
        loopClosed: false,
      };
    }

    let R: number[];
    let tx = initialPose.x;
    let ty = initialPose.y;
    let tz = initialPose.z;
    let meanResidualM = 0;

    if (lockTranslation) {
      const rotR = solveBearingRotationSVD(pairs, bestInliers);
      if (!rotR) {
        return {
          matched: false,
          alignedPose: { ...initialPose },
          inliers: 0,
          residualCm: 0,
          loopClosed: false,
        };
      }
      R = rotR;
      let angErr = 0;
      for (let i = 0; i < bestInliers.length; i++) {
        const pt = pairs[bestInliers[i]];
        const wx = R[0] * pt.rx + R[1] * pt.ry + R[2] * pt.rz;
        const wy = R[3] * pt.rx + R[4] * pt.ry + R[5] * pt.rz;
        const wz = R[6] * pt.rx + R[7] * pt.ry + R[8] * pt.rz;
        const dot = Math.max(-1, Math.min(1, wx * pt.rwx + wy * pt.rwy + wz * pt.rwz));
        // Convert angular residual (at nominal 2.2m wall) into metric cm equivalent
        angErr += Math.acos(dot) * 2.2;
      }
      meanResidualM = angErr / bestInliers.length;
    } else {
      const refined = solveKabschSVD(pairs, bestInliers);
      if (!refined) {
        return {
          matched: false,
          alignedPose: { ...initialPose },
          inliers: 0,
          residualCm: 0,
          loopClosed: false,
        };
      }
      R = refined.R;
      tx = refined.tx;
      ty = refined.ty;
      tz = refined.tz;
      let finalErr = 0;
      for (let i = 0; i < bestInliers.length; i++) {
        const pt = pairs[bestInliers[i]];
        const rx = R[0] * pt.px + R[1] * pt.py + R[2] * pt.pz + tx - pt.qx;
        const ry = R[3] * pt.px + R[4] * pt.py + R[5] * pt.pz + ty - pt.qy;
        const rz = R[6] * pt.px + R[7] * pt.py + R[8] * pt.pz + tz - pt.qz;
        finalErr += Math.hypot(rx, ry, rz);
      }
      meanResidualM = finalErr / bestInliers.length;
    }

    // Extract YXZ Euler pose cleanly from R
    _mat4.set(
      R[0], R[1], R[2], tx,
      R[3], R[4], R[5], ty,
      R[6], R[7], R[8], tz,
      0, 0, 0, 1
    );
    _euler.setFromRotationMatrix(_mat4, 'YXZ');

    const orbPose: CameraPose = {
      x: tx,
      y: ty,
      z: tz,
      pitch: Math.max(-1.05, Math.min(1.05, _euler.x)),
      yaw: _euler.y,
      roll: Math.max(-0.55, Math.min(0.55, _euler.z)),
    };

    const yawDiff = wrapAngleRad(orbPose.yaw - initialPose.yaw);
    const pitchDiff = orbPose.pitch - initialPose.pitch;
    const rollDiff = wrapAngleRad(orbPose.roll - initialPose.roll);
    const angJump = Math.hypot(yawDiff, pitchDiff);
    const transJump = Math.hypot(tx - initialPose.x, ty - initialPose.y, tz - initialPose.z);

    // Protect against weak false consensus jumps; allow large correction when >= 9 inliers agree
    const maxAllowedAng = bestInliers.length >= 9 ? 1.55 : 0.78;
    const maxAllowedTrans = bestInliers.length >= 10 ? 1.8 : 0.9;
    if (angJump > maxAllowedAng || (!lockTranslation && transJump > maxAllowedTrans)) {
      return {
        matched: false,
        alignedPose: { ...initialPose },
        inliers: bestInliers.length,
        residualCm: Number((meanResidualM * 100).toFixed(2)),
        loopClosed: false,
      };
    }

    // Trust high-consensus ORB strongly so it pulls optical flow cleanly across walls
    const weight = Math.min(0.94, 0.55 + bestInliers.length * 0.035);
    const alignedPose: CameraPose = {
      x: lockTranslation ? 0 : initialPose.x + (tx - initialPose.x) * weight,
      y: lockTranslation ? 0 : initialPose.y + (ty - initialPose.y) * weight,
      z: lockTranslation ? 0 : initialPose.z + (tz - initialPose.z) * weight,
      yaw: initialPose.yaw + yawDiff * weight,
      pitch: Math.max(-1.05, Math.min(1.05, initialPose.pitch + pitchDiff * weight)),
      roll: Math.max(-0.55, Math.min(0.55, initialPose.roll + rollDiff * weight)),
    };

    return {
      matched: true,
      alignedPose,
      inliers: bestInliers.length,
      residualCm: Number((meanResidualM * 100).toFixed(2)),
      loopClosed: matchedEarlyLoopKf && bestInliers.length >= 10,
    };
  }

  commitKeyframe(kfId: number, alignedPose: CameraPose, features: OrbFeature3D[]): void {
    if (features.length === 0) return;

    poseToMatrix(alignedPose, _mat4);
    const m = _mat4.elements;
    const count = features.length;
    const worldX = new Float32Array(count);
    const worldY = new Float32Array(count);
    const worldZ = new Float32Array(count);
    const rayWorldX = new Float32Array(count);
    const rayWorldY = new Float32Array(count);
    const rayWorldZ = new Float32Array(count);
    const descriptors = new Uint8Array(count * ORB_DESC_BYTES);

    for (let i = 0; i < count; i++) {
      const f = features[i];
      worldX[i] = m[0] * f.camX + m[4] * f.camY + m[8] * f.camZ + m[12];
      worldY[i] = m[1] * f.camX + m[5] * f.camY + m[9] * f.camZ + m[13];
      worldZ[i] = m[2] * f.camX + m[6] * f.camY + m[10] * f.camZ + m[14];
      rayWorldX[i] = m[0] * f.rayX + m[4] * f.rayY + m[8] * f.rayZ;
      rayWorldY[i] = m[1] * f.rayX + m[5] * f.rayY + m[9] * f.rayZ;
      rayWorldZ[i] = m[2] * f.rayX + m[6] * f.rayY + m[10] * f.rayZ;
      descriptors.set(f.descriptor, i * ORB_DESC_BYTES);
    }

    this.keyframes.push({
      id: kfId,
      pose: { ...alignedPose },
      worldX,
      worldY,
      worldZ,
      rayWorldX,
      rayWorldY,
      rayWorldZ,
      descriptors,
      count,
    });

    if (this.keyframes.length > MAX_ORB_KEYFRAMES) {
      // Keep Keyframe 0 anchored forever for 360° loop closure; prune oldest middle keyframe
      this.keyframes.splice(1, 1);
    }
  }
}
