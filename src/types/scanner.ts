export type RenderMode = 'splats' | 'voxels' | 'mesh' | 'points' | 'wireframe';

export type ColorMode = 'rgb' | 'depth' | 'normals';

export type CameraFacingMode = 'environment' | 'user';

export type CameraSourceState =
  | 'idle'
  | 'requesting'
  | 'active'
  | 'calibration'
  | 'denied'
  | 'error';

export type ScanHealthStatus =
  | 'idle'
  | 'good'
  | 'too_fast'
  | 'bad_position'
  | 'contour_mismatch';

export interface TrackingHealth {
  status: ScanHealthStatus;
  emoji: '🟢' | '🔴';
  message: string;
  velocityPx: number;
  angularVelocityDeg: number;
}

export interface GyroReading {
  available: boolean;
  permissionState: 'unknown' | 'granted' | 'denied' | 'unsupported';
  yaw: number;
  pitch: number;
  roll: number;
  angularVelocityDegSec: number;
}

export interface CameraPose {
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  roll: number;
}

export interface SavedCameraPose {
  id: number;
  timestamp: number;
  pose: CameraPose;
  gyroUsed: boolean;
  contourCount: number;
  fusedCells: number;
}

export interface TrackedFeature {
  x: number;
  y: number;
  dx: number;
  dy: number;
  confidence: number;
  depthEstimate: number;
}

export interface RoomDimensions {
  width: number;
  height: number;
  depth: number;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  cubeCount: number;
  contourCount: number;
}

export interface CameraIntrinsics {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface FrameSnapshot {
  frameId: number;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  luma: Float32Array;
  contourMask: Uint8Array;
  pose: CameraPose;
  gyroUsed: boolean;
  contourCount: number;
  motionVelocity: number;
  angularVelocityDegSec: number;
  timestamp: number;
}

export interface DepthFrame {
  frameId: number;
  width: number;
  height: number;
  depth: Float32Array;
  disparity: Float32Array;
  rgba: Uint8ClampedArray;
  confidence: Float32Array;
  contourMask: Uint8Array;
  contourCount: number;
  features: TrackedFeature[];
  pose: CameraPose;
  parallaxEnergy: number;
  motionVelocity: number;
  angularVelocityDegSec: number;
  avgConfidence: number;
  keyframeRecommended: boolean;
  isNeuralSynced: boolean;
}

export type Scan360Type = 'none' | 'room' | 'object';

export interface ScanConfig {
  depthScale: number;
  densityStep: number;
  smoothing: number;
  pointSize: number;
  voxelSize: number;
  cubeSize: number;
  parallaxWeight: number;
  autoKeyframe: boolean;
  mirrorWebcam: boolean;
  isScanningSpace: boolean;
  scan360Type: Scan360Type;
  faceGenMode: boolean;
  objectRadius: number;
  objectDepthCutoff: number;
  eraserActive: boolean;
  eraserRadius: number;
  showRoomBounds: boolean;
  showCameraPath: boolean;
  useNeuralDepth: boolean;
  edgesOnlyMode: boolean;
  requireContourFit: boolean;
  minContourFit: number;
}

export type NeuralDepthStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface NeuralDepthState {
  status: NeuralDepthStatus;
  progress: number;
  backend: 'webgpu' | 'wasm' | 'none';
  latencyMs: number;
  alignmentResidualCm?: number;
  message?: string;
}

export type FaceGenStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface FaceGenState {
  status: FaceGenStatus;
  faceDetected: boolean;
  landmarkCount: number;
  triangleCount: number;
  expression: string;
  message?: string;
}

export interface SpatialStats {
  livePoints: number;
  accumulatedPoints: number;
  voxelCount: number;
  keyframeCount: number;
  trackedFeatures: number;
  fps: number;
  parallaxScore: number;
  cubeCellCount: number;
  contourCellCount: number;
  alignmentResidualCm: number;
  contourFitScore: number;
  contourAcceptedCount: number;
  contourRejectedCount: number;
  droppedFastCount: number;
  anchoredEdgeCount: number;
  meshTriangleCount: number;
  meshReductionPct: number;
  roomDimensions: RoomDimensions | null;
}

export interface VideoDeviceOption {
  deviceId: string;
  label: string;
}
