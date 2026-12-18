import {
  FaceLandmarker,
  FilesetResolver,
  type FaceLandmarkerResult,
} from '@mediapipe/tasks-vision';
import type { FaceGenStatus } from '../types/scanner';

export interface FaceMeshResult {
  detected: boolean;
  positions: Float32Array;
  colors: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
  expression: string;
}

const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const CANONICAL_FACE_VERTS = 478;
const TESSELATION_VERTS = 468;

function extractManifoldFaceTriangles(): Uint32Array {
  const adj: Set<number>[] = Array.from({ length: TESSELATION_VERTS }, () => new Set<number>());
  for (const conn of FaceLandmarker.FACE_LANDMARKS_TESSELATION) {
    const a = conn.start;
    const b = conn.end;
    if (a < TESSELATION_VERTS && b < TESSELATION_VERTS && a !== b) {
      adj[a].add(b);
      adj[b].add(a);
    }
  }

  const tris: number[] = [];
  for (let i = 0; i < TESSELATION_VERTS; i++) {
    for (const j of adj[i]) {
      if (j <= i) continue;
      for (const k of adj[i]) {
        if (k <= j) continue;
        if (adj[j].has(k)) {
          tris.push(i, j, k);
        }
      }
    }
  }
  return new Uint32Array(tris);
}

function summarizeExpression(result: FaceLandmarkerResult): string {
  const categories = result.faceBlendshapes?.[0]?.categories;
  if (!categories || categories.length === 0) return 'Neutral';

  const getScore = (name: string): number =>
    categories.find((c) => c.categoryName === name)?.score ?? 0;

  const smile = (getScore('mouthSmileLeft') + getScore('mouthSmileRight')) * 0.5;
  const jawOpen = getScore('jawOpen');
  const browUp = (getScore('browOuterUpLeft') + getScore('browOuterUpRight')) * 0.5;
  const blink = (getScore('eyeBlinkLeft') + getScore('eyeBlinkRight')) * 0.5;
  const pucker = getScore('mouthPucker');

  if (jawOpen > 0.38) return 'Surprised';
  if (smile > 0.35) return 'Smiling';
  if (blink > 0.52) return 'Blinking';
  if (browUp > 0.42) return 'Raised Brows';
  if (pucker > 0.42) return 'Pucker';
  return 'Neutral';
}

export class FaceMeshGenerator {
  private landmarker: FaceLandmarker | null = null;
  private initPromise: Promise<void> | null = null;
  private status: FaceGenStatus = 'idle';
  private errorMessage: string | undefined;

  private readonly faceTriangles: Uint32Array;
  private readonly positions = new Float32Array(CANONICAL_FACE_VERTS * 3);
  private readonly colors = new Float32Array(CANONICAL_FACE_VERTS * 3);
  private readonly normals = new Float32Array(CANONICAL_FACE_VERTS * 3);
  private hasPreviousPose = false;
  private lastTimestampMs = 0;

  // Offscreen sampler for extracting sharp per-landmark RGB skin/hair/eye tones
  private sampleCanvas: HTMLCanvasElement;
  private sampleCtx: CanvasRenderingContext2D;
  private sampleW = 320;
  private sampleH = 240;

  constructor() {
    this.faceTriangles = extractManifoldFaceTriangles();
    this.sampleCanvas = document.createElement('canvas');
    this.sampleCanvas.width = this.sampleW;
    this.sampleCanvas.height = this.sampleH;
    const ctx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Failed to create 2D sampling canvas for Face Gen');
    }
    this.sampleCtx = ctx;
  }

  getStatus(): { status: FaceGenStatus; message?: string; triangleCount: number } {
    return {
      status: this.status,
      message: this.errorMessage,
      triangleCount: this.faceTriangles.length / 3,
    };
  }

  async ensureInitialized(): Promise<void> {
    if (this.landmarker) return;
    if (this.initPromise) return this.initPromise;

    this.status = 'loading';
    this.errorMessage = undefined;

    this.initPromise = (async () => {
      const origConsoleError = console.error.bind(console);
      const origConsoleRef = console.error;
      // Emscripten binds `var err = console.error.bind(console)` when loading the MediaPipe WASM module.
      // Downgrade C++ TFLite/Abseil INFO and WARNING stderr messages to console.debug while preserving real errors.
      console.error = (...args: unknown[]) => {
        const msg = args.map((a) => String(a)).join(' ');
        if (
          /^(?:INFO:|WARNING:|[IW]\d{4}\s)/i.test(msg.trim()) ||
          /Created TensorFlow Lite|XNNPACK delegate|OpenGL error checking is disabled|gl_context/i.test(msg)
        ) {
          console.debug('[MediaPipe]', ...args);
          return;
        }
        origConsoleError(...args);
      };

      try {
        const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
        try {
          this.landmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: FACE_MODEL_URL,
              delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: false,
            minFaceDetectionConfidence: 0.45,
            minFacePresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          });
        } catch {
          // Automatic CPU delegate fallback if WebGL GPU delegate is unavailable
          this.landmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: FACE_MODEL_URL,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: false,
          });
        }
        this.status = 'ready';
      } catch (err) {
        this.status = 'error';
        this.errorMessage =
          err instanceof Error ? err.message : 'Unable to initialize MediaPipe Face Landmarker';
        this.initPromise = null;
        throw err;
      } finally {
        console.error = origConsoleRef;
      }
    })();

    return this.initPromise;
  }

  reset(): void {
    this.hasPreviousPose = false;
    this.positions.fill(0);
    this.colors.fill(0);
    this.normals.fill(0);
  }

  processFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    timestampMs: number,
    depthScale: number,
    mirrorX: boolean
  ): FaceMeshResult | null {
    if (!this.landmarker || this.status !== 'ready') return null;

    if (source instanceof HTMLVideoElement) {
      if (source.readyState < 2 || source.videoWidth === 0 || source.videoHeight === 0) {
        return null;
      }
    }

    const safeTimestamp = Math.max(this.lastTimestampMs + 1, Math.round(timestampMs));
    this.lastTimestampMs = safeTimestamp;

    const srcW =
      source instanceof HTMLVideoElement ? source.videoWidth : source.width;
    const srcH =
      source instanceof HTMLVideoElement ? source.videoHeight : source.height;
    const aspect = srcW > 0 && srcH > 0 ? srcW / srcH : 4 / 3;

    // Mirror handling matches camera preview so left/right stays natural
    this.sampleCtx.save();
    this.sampleCtx.clearRect(0, 0, this.sampleW, this.sampleH);
    if (mirrorX) {
      this.sampleCtx.translate(this.sampleW, 0);
      this.sampleCtx.scale(-1, 1);
    }
    this.sampleCtx.drawImage(source, 0, 0, this.sampleW, this.sampleH);
    this.sampleCtx.restore();

    const result = this.landmarker.detectForVideo(this.sampleCanvas, safeTimestamp);
    const landmarks = result.faceLandmarks?.[0];

    if (!landmarks || landmarks.length === 0) {
      return {
        detected: false,
        positions: this.positions,
        colors: this.colors,
        normals: this.normals,
        indices: this.faceTriangles,
        vertexCount: 0,
        triangleCount: 0,
        expression: 'No face detected',
      };
    }

    const rgba = this.sampleCtx.getImageData(0, 0, this.sampleW, this.sampleH).data;
    const count = Math.min(CANONICAL_FACE_VERTS, landmarks.length);

    // Compute normalized face centroid & head scale in world meters
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (let i = 0; i < count; i++) {
      const lm = landmarks[i];
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.y > maxY) maxY = lm.y;
    }

    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const faceSpanX = Math.max(0.08, (maxX - minX) * aspect);
    // Normalize face width around realistic human head breadth (~0.24m scaled smoothly)
    const worldScale = 0.25 / faceSpanX;
    const reliefScale = 0.27 * Math.max(0.55, Math.min(1.65, depthScale));
    const smoothAlpha = this.hasPreviousPose ? 0.52 : 1.0;

    for (let i = 0; i < count; i++) {
      const lm = landmarks[i];
      const wx = (lm.x - cx) * aspect * worldScale;
      const wy = -(lm.y - cy) * worldScale + 0.05;
      // MediaPipe landmark z is negative toward the camera; invert so nose points toward +Z
      const wz = -0.55 - lm.z * reliefScale * (faceSpanX / 0.35);

      const i3 = i * 3;
      if (this.hasPreviousPose) {
        this.positions[i3] += (wx - this.positions[i3]) * smoothAlpha;
        this.positions[i3 + 1] += (wy - this.positions[i3 + 1]) * smoothAlpha;
        this.positions[i3 + 2] += (wz - this.positions[i3 + 2]) * smoothAlpha;
      } else {
        this.positions[i3] = wx;
        this.positions[i3 + 1] = wy;
        this.positions[i3 + 2] = wz;
      }

      // 3x3 micro-averaged RGB sample to prevent single-pixel chroma noise
      const px = Math.max(1, Math.min(this.sampleW - 2, Math.round(lm.x * (this.sampleW - 1))));
      const py = Math.max(1, Math.min(this.sampleH - 2, Math.round(lm.y * (this.sampleH - 1))));
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const p4 = ((py + dy) * this.sampleW + (px + dx)) * 4;
          sr += rgba[p4];
          sg += rgba[p4 + 1];
          sb += rgba[p4 + 2];
        }
      }
      const inv = 1 / (255 * 9);
      const r = sr * inv;
      const g = sg * inv;
      const b = sb * inv;

      if (this.hasPreviousPose) {
        this.colors[i3] += (r - this.colors[i3]) * 0.4;
        this.colors[i3 + 1] += (g - this.colors[i3 + 1]) * 0.4;
        this.colors[i3 + 2] += (b - this.colors[i3 + 2]) * 0.4;
      } else {
        this.colors[i3] = r;
        this.colors[i3 + 1] = g;
        this.colors[i3 + 2] = b;
      }
    }

    // Orient triangle winding toward +Z once and accumulate smooth vertex normals
    this.normals.fill(0);
    const triLen = this.faceTriangles.length;
    for (let t = 0; t < triLen; t += 3) {
      const i0 = this.faceTriangles[t];
      const i1 = this.faceTriangles[t + 1];
      const i2 = this.faceTriangles[t + 2];

      const a3 = i0 * 3;
      const b3 = i1 * 3;
      const c3 = i2 * 3;

      const abx = this.positions[b3] - this.positions[a3];
      const aby = this.positions[b3 + 1] - this.positions[a3 + 1];
      const abz = this.positions[b3 + 2] - this.positions[a3 + 2];

      const acx = this.positions[c3] - this.positions[a3];
      const acy = this.positions[c3 + 1] - this.positions[a3 + 1];
      const acz = this.positions[c3 + 2] - this.positions[a3 + 2];

      let nx = aby * acz - abz * acy;
      let ny = abz * acx - abx * acz;
      let nz = abx * acy - aby * acx;

      if (nz < 0) {
        this.faceTriangles[t + 1] = i2;
        this.faceTriangles[t + 2] = i1;
        nx = -nx;
        ny = -ny;
        nz = -nz;
      }

      this.normals[a3] += nx;
      this.normals[a3 + 1] += ny;
      this.normals[a3 + 2] += nz;
      this.normals[b3] += nx;
      this.normals[b3 + 1] += ny;
      this.normals[b3 + 2] += nz;
      this.normals[c3] += nx;
      this.normals[c3 + 1] += ny;
      this.normals[c3 + 2] += nz;
    }

    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const len =
        Math.hypot(this.normals[i3], this.normals[i3 + 1], this.normals[i3 + 2]) || 1;
      this.normals[i3] /= len;
      this.normals[i3 + 1] /= len;
      this.normals[i3 + 2] /= len;
    }

    this.hasPreviousPose = true;

    return {
      detected: true,
      positions: this.positions,
      colors: this.colors,
      normals: this.normals,
      indices: this.faceTriangles,
      vertexCount: count,
      triangleCount: triLen / 3,
      expression: summarizeExpression(result),
    };
  }

  dispose(): void {
    this.landmarker?.close();
    this.landmarker = null;
    this.initPromise = null;
    this.status = 'idle';
  }
}
