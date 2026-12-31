import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Info, X } from 'lucide-react';
import { SpatialViewport, type CameraPreset } from './scene/SpatialViewport';
import { SpatialVisionEngine } from './vision/spatialVisionEngine';
import { CalibrationFeedGenerator } from './vision/calibrationFeed';
import { isMobileBrowser, MobileGyroTracker } from './vision/mobileGyroTracker';
import { FaceMeshGenerator } from './vision/faceMeshGenerator';
import { ViewfinderOverlay } from './components/ViewfinderOverlay';
import { ControlDock } from './components/ControlDock';
import { PanoramaRingOverlay } from './components/PanoramaRingOverlay';
import { AboutModal } from './components/AboutModal';
import type {
  CameraFacingMode,
  CameraPose,
  CameraSourceState,
  ColorMode,
  DepthFrame,
  FaceGenState,
  GyroReading,
  NeuralDepthState,
  RenderMode,
  ScanConfig,
  SpatialStats,
  TrackingHealth,
  VideoDeviceOption,
} from './types/scanner';

const TOTAL_360_SECTORS = 24;

const INITIAL_CONFIG: ScanConfig = {
  depthScale: 1.0,
  densityStep: 2,
  smoothing: 2,
  pointSize: 4.4,
  voxelSize: 0.03,
  cubeSize: 0.03,
  parallaxWeight: 0.55,
  autoKeyframe: true,
  mirrorWebcam: false,
  isScanningSpace: false,
  scan360Type: 'none',
  faceGenMode: false,
  objectRadius: 1.9,
  objectDepthCutoff: 0.36,
  eraserActive: false,
  eraserRadius: 0.38,
  showRoomBounds: true,
  showCameraPath: true,
  useNeuralDepth: true,
  edgesOnlyMode: false,
  requireContourFit: true,
  minContourFit: 0.42,
};

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function App() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const viewportRef = useRef<SpatialViewport | null>(null);
  const engineRef = useRef<SpatialVisionEngine | null>(null);
  const calibrationRef = useRef<CalibrationFeedGenerator | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const manualKeyframePendingRef = useRef(false);
  const firstKeyframeCapturedRef = useRef(false);
  const gyroTrackerRef = useRef<MobileGyroTracker | null>(null);
  const neuralWorkerRef = useRef<Worker | null>(null);
  const neuralBusyRef = useRef(false);
  const neuralStatusRef = useRef<NeuralDepthState['status']>('idle');
  const lastNeuralSentRef = useRef(0);
  const keyframeNeededRef = useRef(false);
  const lastContourMismatchTimeRef = useRef(0);
  const lastContourFitRef = useRef(0);
  const lastRejectedCountRef = useRef(0);
  const lastKeyframeTimeRef = useRef(0);
  const lastFusedPoseRef = useRef<CameraPose | null>(null);
  const latestFrameRef = useRef<DepthFrame | null>(null);
  const latestGyroUsedRef = useRef(false);
  const faceGenRef = useRef<FaceMeshGenerator | null>(null);
  const droppedFastLocalRef = useRef(0);
  const lastDropCountTimeRef = useRef(0);

  const isMobile = useMemo(() => isMobileBrowser(), []);

  const [cameraState, setCameraState] = useState<CameraSourceState>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [devices, setDevices] = useState<VideoDeviceOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [facingMode, setFacingMode] = useState<CameraFacingMode>('environment');
  const [renderMode, setRenderMode] = useState<RenderMode>('splats');
  const [colorMode, setColorMode] = useState<ColorMode>('rgb');
  const [autoTurntable, setAutoTurntable] = useState(false);
  const [config, setConfig] = useState<ScanConfig>(INITIAL_CONFIG);
  const configRef = useRef<ScanConfig>(INITIAL_CONFIG);
  const [neuralDepth, setNeuralDepth] = useState<NeuralDepthState>({
    status: 'idle',
    progress: 0,
    backend: 'none',
    latencyMs: 0,
  });
  const [faceState, setFaceState] = useState<FaceGenState>({
    status: 'idle',
    faceDetected: false,
    landmarkCount: 0,
    triangleCount: 0,
    expression: 'Neutral',
  });

  const [gyroReading, setGyroReading] = useState<GyroReading>({
    available: false,
    permissionState: 'unknown',
    yaw: 0,
    pitch: 0,
    roll: 0,
    angularVelocityDegSec: 0,
  });

  const [sectors360, setSectors360] = useState<boolean[]>(() =>
    Array(TOTAL_360_SECTORS).fill(false)
  );
  const sectors360Ref = useRef<boolean[]>(Array(TOTAL_360_SECTORS).fill(false));
  const [currentSector360, setCurrentSector360] = useState(0);

  const [trackingHealth, setTrackingHealth] = useState<TrackingHealth>({
    status: 'idle',
    emoji: '🟢',
    message: 'Camera ready',
    velocityPx: 0,
    angularVelocityDeg: 0,
  });

  const [latestFrame, setLatestFrame] = useState<DepthFrame | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);
  const [guideHidden, setGuideHidden] = useState(false);
  const [hasExportedOrSwitchedMode, setHasExportedOrSwitchedMode] = useState(false);
  const [stats, setStats] = useState<SpatialStats>({
    livePoints: 0,
    accumulatedPoints: 0,
    voxelCount: 0,
    keyframeCount: 0,
    trackedFeatures: 0,
    fps: 0,
    parallaxScore: 0,
    cubeCellCount: 0,
    contourCellCount: 0,
    alignmentResidualCm: 0,
    contourFitScore: 0,
    contourAcceptedCount: 0,
    contourRejectedCount: 0,
    droppedFastCount: 0,
    anchoredEdgeCount: 0,
    meshTriangleCount: 0,
    meshReductionPct: 0,
    roomDimensions: null,
  });

  useEffect(() => {
    if (!isMobile) return;
    const tracker = new MobileGyroTracker((reading) => {
      setGyroReading(reading);
    });
    gyroTrackerRef.current = tracker;
    return () => {
      tracker.stopListening();
      gyroTrackerRef.current = null;
    };
  }, [isMobile]);

  useEffect(() => {
    configRef.current = config;
    viewportRef.current?.setPointSize(config.pointSize);
    viewportRef.current?.setEraserConfig(config.eraserActive, config.eraserRadius);
    viewportRef.current?.setRoomOverlayVisibility(
      config.showRoomBounds,
      config.showCameraPath
    );
  }, [config]);

  // Mount Three.js 3D Viewport once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const viewport = new SpatialViewport(
      container,
      (lost) => {
        setContextLost(lost);
      },
      (info) => {
        setStats((prev) => ({
          ...prev,
          accumulatedPoints: info.cubeCellCount,
          cubeCellCount: info.cubeCellCount,
          contourCellCount: info.contourCellCount,
          keyframeCount: info.keyframeCount,
          contourFitScore: info.contourFitScore,
          contourAcceptedCount: info.contourAcceptedCount,
          contourRejectedCount: info.contourRejectedCount,
          droppedFastCount: Math.max(prev.droppedFastCount, info.droppedFastCount + droppedFastLocalRef.current),
          anchoredEdgeCount: info.anchoredEdgeCount,
          meshTriangleCount: info.meshTriangleCount,
          meshReductionPct: info.meshReductionPct,
          roomDimensions: info.roomDimensions,
        }));
      }
    );
    viewport.setRenderMode('splats');
    viewportRef.current = viewport;
    engineRef.current = new SpatialVisionEngine(320, 240);

    return () => {
      viewport.dispose();
      faceGenRef.current?.dispose();
      faceGenRef.current = null;
      viewportRef.current = null;
      engineRef.current = null;
    };
  }, []);

  // Lazy-initialize MediaPipe Face Landmarker when Face Gen mode is enabled
  useEffect(() => {
    if (!config.faceGenMode) return;
    if (!faceGenRef.current) {
      faceGenRef.current = new FaceMeshGenerator();
    }
    const gen = faceGenRef.current;
    const st = gen.getStatus();
    if (st.status === 'ready') {
      setFaceState((prev) => ({
        ...prev,
        status: 'ready',
        triangleCount: st.triangleCount,
      }));
      return;
    }
    setFaceState((prev) => ({ ...prev, status: 'loading' }));
    void gen
      .ensureInitialized()
      .then(() => {
        const readySt = gen.getStatus();
        setFaceState((prev) => ({
          ...prev,
          status: readySt.status,
          triangleCount: readySt.triangleCount,
        }));
      })
      .catch((err) => {
        setFaceState((prev) => ({
          ...prev,
          status: 'error',
          message: err instanceof Error ? err.message : 'Face Gen init failed',
        }));
      });
  }, [config.faceGenMode]);

  // Background AI Neural Depth Worker (Depth Anything V2 via Transformers.js)
  useEffect(() => {
    const isFeed = cameraState === 'active' || cameraState === 'calibration';
    if (!isFeed || !config.useNeuralDepth || config.faceGenMode) return;

    if (!neuralWorkerRef.current) {
      const worker = new Worker(
        new URL('./workers/neuralDepth.worker.ts', import.meta.url),
        { type: 'module' }
      );
      worker.onmessage = (event: MessageEvent) => {
        const msg = event.data as
          | { type: 'PROGRESS'; progress: number }
          | { type: 'READY'; backend: 'webgpu' | 'wasm' }
          | {
              type: 'DEPTH';
              frameId: number;
              disparityBuffer: ArrayBuffer;
              width: number;
              height: number;
              latencyMs: number;
              backend: 'webgpu' | 'wasm';
            }
          | { type: 'ERROR'; message: string };

        if (msg.type === 'PROGRESS') {
          neuralStatusRef.current = neuralStatusRef.current === 'ready' ? 'ready' : 'loading';
          setNeuralDepth((prev) => ({
            ...prev,
            status: prev.status === 'ready' ? 'ready' : 'loading',
            progress: msg.progress,
          }));
        } else if (msg.type === 'READY') {
          neuralBusyRef.current = false;
          neuralStatusRef.current = 'ready';
          setNeuralDepth((prev) => ({
            ...prev,
            status: 'ready',
            progress: 100,
            backend: msg.backend,
          }));
        } else if (msg.type === 'DEPTH') {
          neuralBusyRef.current = false;
          neuralStatusRef.current = 'ready';
          const engine = engineRef.current;
          const viewport = viewportRef.current;
          let residualCm: number | undefined;

          if (engine) {
            const resolved = engine.resolveNeuralDisparity(
              msg.frameId,
              new Float32Array(msg.disparityBuffer),
              msg.width,
              msg.height
            );

            const cfg = configRef.current;
            let autoMoved = false;
            if (resolved.snapshot && cfg.autoKeyframe) {
              const prevPose = lastFusedPoseRef.current;
              let deltaSinceFused = 999;
              if (prevPose) {
                let dYaw = resolved.snapshot.pose.yaw - prevPose.yaw;
                while (dYaw > Math.PI) dYaw -= Math.PI * 2;
                while (dYaw < -Math.PI) dYaw += Math.PI * 2;
                deltaSinceFused =
                  Math.hypot(
                    resolved.snapshot.pose.x - prevPose.x,
                    resolved.snapshot.pose.y - prevPose.y,
                    resolved.snapshot.pose.z - prevPose.z
                  ) +
                  Math.abs(dYaw) +
                  Math.abs(resolved.snapshot.pose.pitch - prevPose.pitch);
              }
              const elapsedSinceFused = performance.now() - lastKeyframeTimeRef.current;
              autoMoved = deltaSinceFused > 0.06 || elapsedSinceFused > 600;
            }

            const wantsFusion =
              cfg.useNeuralDepth &&
              cfg.isScanningSpace &&
              resolved.snapshot &&
              (manualKeyframePendingRef.current ||
                !firstKeyframeCapturedRef.current ||
                keyframeNeededRef.current ||
                autoMoved);

            if (wantsFusion && resolved.snapshot && viewport) {
              manualKeyframePendingRef.current = false;
              keyframeNeededRef.current = false;
              const res = viewport.fuseSyncedNeuralKeyframe(
                resolved.snapshot,
                resolved.disparity,
                cfg
              );
              lastContourFitRef.current = res.fitScore;
              lastRejectedCountRef.current = res.contourRejectedCount;
              if (res.accepted) {
                firstKeyframeCapturedRef.current = true;
                lastKeyframeTimeRef.current = performance.now();
                lastFusedPoseRef.current = { ...res.alignedPose };
                engine.applyAlignedPoseCorrection(
                  resolved.snapshot.pose,
                  res.alignedPose,
                  resolved.snapshot.gyroUsed
                );
                engine.markKeyframeCaptured(res.alignedPose);
                residualCm = res.residualCm;
              } else {
                lastContourMismatchTimeRef.current = performance.now();
              }
            }
          }

          setNeuralDepth((prev) => ({
            status: 'ready',
            progress: 100,
            backend: msg.backend,
            latencyMs: msg.latencyMs,
            alignmentResidualCm: residualCm ?? prev.alignmentResidualCm,
          }));
        } else if (msg.type === 'ERROR') {
          neuralBusyRef.current = false;
          neuralStatusRef.current = 'error';
          setNeuralDepth((prev) => ({
            ...prev,
            status: 'error',
            message: msg.message,
          }));
        }
      };
      neuralWorkerRef.current = worker;
      neuralStatusRef.current = 'loading';
      setNeuralDepth((prev) => ({ ...prev, status: 'loading', progress: 5 }));
      worker.postMessage({ type: 'LOAD' });
    }
  }, [cameraState, config.useNeuralDepth, config.faceGenMode]);

  useEffect(() => {
    return () => {
      neuralWorkerRef.current?.terminate();
      neuralWorkerRef.current = null;
    };
  }, []);

  // Stop active webcam tracks cleanly
  const stopMediaStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const enumerateCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = list
        .filter((d) => d.kind === 'videoinput')
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `Camera ${idx + 1}`,
        }));
      setDevices(videoInputs);
      if (videoInputs.length > 0 && !selectedDeviceId) {
        setSelectedDeviceId(videoInputs[0].deviceId);
      }
    } catch {
      // Ignore device enumeration errors if permission was not yet granted
    }
  }, [selectedDeviceId]);

  const startWebcam = useCallback(
    async (options?: { deviceId?: string; facing?: CameraFacingMode }) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraState('error');
        setErrorMessage('This browser does not support webcam capture.');
        return;
      }

      stopMediaStream();
      setErrorMessage(null);
      setCameraState('requesting');

      const targetFacing = options?.facing ?? facingMode;
      const explicitDeviceId = options?.deviceId;

      const acquireStream = async (): Promise<MediaStream> => {
        if (explicitDeviceId) {
          return navigator.mediaDevices.getUserMedia({
            video: {
              deviceId: { exact: explicitDeviceId },
              width: { ideal: 1280 },
              height: { ideal: 720 },
            },
            audio: false,
          });
        }

        try {
          return await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { exact: targetFacing },
              width: { ideal: 1280 },
              height: { ideal: 720 },
            },
            audio: false,
          });
        } catch (err) {
          // Desktop webcams or single-camera devices throw OverconstrainedError on exact facingMode
          if (
            err instanceof DOMException &&
            (err.name === 'OverconstrainedError' || err.name === 'NotFoundError')
          ) {
            return navigator.mediaDevices.getUserMedia({
              video: {
                facingMode: { ideal: targetFacing },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              },
              audio: false,
            });
          }
          throw err;
        }
      };

      try {
        const stream = await acquireStream();

        streamRef.current = stream;
        const activeTrack = stream.getVideoTracks()[0];
        const trackSettings = activeTrack?.getSettings();
        if (trackSettings?.deviceId) {
          setSelectedDeviceId(trackSettings.deviceId);
        }
        if (trackSettings?.facingMode === 'user' || trackSettings?.facingMode === 'environment') {
          setFacingMode(trackSettings.facingMode);
        }

        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await video.play();
        }

        engineRef.current?.resetTracking();
        firstKeyframeCapturedRef.current = false;
        lastFusedPoseRef.current = null;
        if (isMobile) {
          void gyroTrackerRef.current?.requestAndStart();
          gyroTrackerRef.current?.resetBaseline();
        }
        setCameraState('active');
        setConfig((prev) => ({ ...prev, isScanningSpace: true }));
        await enumerateCameras();
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Unable to access webcam.';
        const isDenied =
          err instanceof DOMException &&
          (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError');
        setCameraState(isDenied ? 'denied' : 'error');
        setErrorMessage(
          isDenied
            ? 'Camera permission was declined. Allow webcam access or launch the calibration rig.'
            : msg
        );
      }
    },
    [enumerateCameras, facingMode, stopMediaStream]
  );

  const stopFeed = useCallback(() => {
    const latest = latestFrameRef.current;
    const cfg = configRef.current;
    const hasReliableDepth =
      latest !== null &&
      (latest.isNeuralSynced || !cfg.useNeuralDepth || cameraState === 'calibration');
    if (
      (viewportRef.current?.getCubeCellCount() ?? 0) === 0 &&
      hasReliableDepth &&
      latest &&
      viewportRef.current
    ) {
      viewportRef.current.flushLatestFrameFallback(
        latest,
        cfg,
        latestGyroUsedRef.current
      );
    }
    stopMediaStream();
    setCameraState('idle');
    setConfig((prev) => ({ ...prev, isScanningSpace: false }));
  }, [cameraState, stopMediaStream]);

  const startCalibrationRig = useCallback(() => {
    stopMediaStream();
    setErrorMessage(null);
    if (!calibrationRef.current) {
      calibrationRef.current = new CalibrationFeedGenerator(480, 360);
    }
    engineRef.current?.resetTracking();
    firstKeyframeCapturedRef.current = false;
    lastFusedPoseRef.current = null;
    setCameraState('calibration');
    setConfig((prev) => ({ ...prev, isScanningSpace: true }));
  }, [stopMediaStream]);

  // Continuous Computer Vision & 3D Projection Loop while feed is active
  useEffect(() => {
    if (cameraState !== 'active' && cameraState !== 'calibration') return;

    let rafId = 0;
    let lastTime = performance.now();
    let fpsAccumulator = 0;
    let frameCounter = 0;
    let currentFps = 0;
    let lastFrameProcess = 0;

    const loop = (now: number) => {
      rafId = requestAnimationFrame(loop);

      // Process vision pipeline at ~24-30 Hz so WebGL render stays ultra-responsive
      if (now - lastFrameProcess < 34) return;
      const dt = Math.min(0.1, (now - lastTime) / 1000);
      lastTime = now;
      lastFrameProcess = now;

      const engine = engineRef.current;
      const viewport = viewportRef.current;
      if (!engine || !viewport) return;

      let source: HTMLVideoElement | HTMLCanvasElement | null = null;
      if (cameraState === 'active') {
        source = videoRef.current;
      } else if (cameraState === 'calibration' && calibrationRef.current) {
        source = calibrationRef.current.renderFrame(dt);
      }

      if (!source) return;

      const cfg = configRef.current;

      // Dedicated MediaPipe 3D Face Gen pipeline (478 landmarks, 854 triangles, expressions)
      if (cfg.faceGenMode) {
        const gen = faceGenRef.current;
        if (gen) {
          const st = gen.getStatus();
          if (st.status === 'ready') {
            const faceRes = gen.processFrame(
              source,
              now,
              cfg.depthScale,
              cfg.mirrorWebcam
            );
            if (faceRes) {
              viewport.updateFromFaceGen(faceRes);
              setFaceState({
                status: 'ready',
                faceDetected: faceRes.detected,
                landmarkCount: faceRes.vertexCount,
                triangleCount: faceRes.triangleCount,
                expression: faceRes.expression,
              });
              setTrackingHealth({
                status: faceRes.detected ? 'good' : 'bad_position',
                emoji: faceRes.detected ? '🟢' : '🔴',
                message: faceRes.detected
                  ? `Face Gen locked · ${faceRes.expression} (${faceRes.triangleCount} tris)`
                  : 'Center your face in the camera to sculpt 3D mesh',
                velocityPx: 0,
                angularVelocityDeg: 0,
              });
            }
          }
        }
        fpsAccumulator += dt;
        frameCounter++;
        if (fpsAccumulator >= 0.5) {
          currentFps = Math.round(frameCounter / fpsAccumulator);
          fpsAccumulator = 0;
          frameCounter = 0;
        }
        setStats((prev) => ({
          ...prev,
          fps: currentFps,
          livePoints: 478,
        }));
        return;
      }

      const currentGyro = isMobile ? gyroTrackerRef.current?.getReading() : undefined;
      const depthFrame = engine.processVideoFrame(source, cfg, currentGyro);
      if (!depthFrame) return;

      latestFrameRef.current = depthFrame;
      latestGyroUsedRef.current = Boolean(currentGyro?.available);

      // Compute fast-motion guard BEFORE Neural-MVS dispatch or keyframe fusion
      // Pose tracking continues smoothly so camera orientation stays aware across rapid pans,
      // while blurred fast frames are dropped before neural triangulation or mesh baking.
      const angVel = currentGyro?.available
        ? currentGyro.angularVelocityDegSec
        : depthFrame.angularVelocityDegSec;
      const tooFast = depthFrame.motionVelocity > 6.0 || angVel > 44;

      if (tooFast && cfg.isScanningSpace && now - lastDropCountTimeRef.current > 260) {
        lastDropCountTimeRef.current = now;
        droppedFastLocalRef.current++;
      }

      // Dispatch async frame at 224x168 (exact 4:3 ViT patch-14 multiple) ONLY when steady, ready & idle
      if (
        !tooFast &&
        cfg.useNeuralDepth &&
        neuralStatusRef.current === 'ready' &&
        neuralWorkerRef.current &&
        !neuralBusyRef.current &&
        now - lastNeuralSentRef.current > 45
      ) {
        const packet = engine.prepareInferenceFrame(224, 168);
        if (packet) {
          neuralBusyRef.current = true;
          lastNeuralSentRef.current = now;
          neuralWorkerRef.current.postMessage(
            {
              type: 'ESTIMATE',
              frameId: packet.frameId,
              rgbaBuffer: packet.rgbaBuffer,
              width: packet.width,
              height: packet.height,
            },
            [packet.rgbaBuffer]
          );
        }
      }

      // 360-degree angular sector coverage tracking (room or around-object)
      let new360SectorKeyframe = false;
      if (cfg.scan360Type !== 'none' && cfg.isScanningSpace && !tooFast) {
        const yawDeg = (((depthFrame.pose.yaw * 180) / Math.PI) % 360 + 360) % 360;
        const sectorIdx = Math.floor(yawDeg / (360 / TOTAL_360_SECTORS)) % TOTAL_360_SECTORS;
        setCurrentSector360(sectorIdx);
        if (!sectors360Ref.current[sectorIdx]) {
          sectors360Ref.current[sectorIdx] = true;
          setSectors360([...sectors360Ref.current]);
          new360SectorKeyframe = true;
        }
      }

      // Compute green/red tracking health for camera position, velocity & contour fit
      const hasStrongContours = depthFrame.contourCount >= 14;
      const badPosition =
        depthFrame.avgConfidence < 0.08 &&
        !hasStrongContours &&
        depthFrame.features.length < 3;
      const recentContourMismatch =
        cfg.requireContourFit &&
        performance.now() - lastContourMismatchTimeRef.current < 1800;

      if (tooFast) {
        setTrackingHealth({
          status: 'too_fast',
          emoji: '🔴',
          message: `Moving too fast — fast frame dropped (${droppedFastLocalRef.current} skipped), hold steady`,
          velocityPx: depthFrame.motionVelocity,
          angularVelocityDeg: angVel,
        });
      } else if (badPosition) {
        setTrackingHealth({
          status: 'bad_position',
          emoji: '🔴',
          message: 'Bad camera position — aim at wall corners or lights',
          velocityPx: depthFrame.motionVelocity,
          angularVelocityDeg: angVel,
        });
      } else if (recentContourMismatch) {
        setTrackingHealth({
          status: 'contour_mismatch',
          emoji: '🔴',
          message: `Contours mismatch (${lastContourFitRef.current}% fit) — realign to saved edges`,
          velocityPx: depthFrame.motionVelocity,
          angularVelocityDeg: angVel,
        });
      } else {
        const fitLabel =
          lastContourFitRef.current > 0 ? ` · Contours locked (${lastContourFitRef.current}%)` : '';
        setTrackingHealth({
          status: 'good',
          emoji: '🟢',
          message: `${currentGyro?.available ? 'Steady · Gyro locked' : 'Steady tracking'}${fitLabel}`,
          velocityPx: depthFrame.motionVelocity,
          angularVelocityDeg: angVel,
        });
      }

      const isSteady = !tooFast && !badPosition;
      const needsFirstAnchor =
        isSteady &&
        cfg.isScanningSpace &&
        !firstKeyframeCapturedRef.current &&
        (depthFrame.features.length >= 4 || depthFrame.contourCount >= 24);
      const periodicSweepTrigger =
        isSteady &&
        cfg.isScanningSpace &&
        cfg.autoKeyframe &&
        now - lastKeyframeTimeRef.current > 1100;
      const shouldQueueKeyframe =
        (manualKeyframePendingRef.current && !tooFast) ||
        needsFirstAnchor ||
        (isSteady &&
          (new360SectorKeyframe ||
            periodicSweepTrigger ||
            (cfg.isScanningSpace && cfg.autoKeyframe && depthFrame.keyframeRecommended)));

      if (shouldQueueKeyframe) {
        keyframeNeededRef.current = true;
      }

      // Only commit synchronous CV keyframes when AI Depth is explicitly turned off or failed,
      // preventing heuristic CV depth from poisoning Contour Memory while AI weights finish loading.
      const captureSyncCvKeyframe =
        (!cfg.useNeuralDepth || neuralStatusRef.current === 'error') &&
        shouldQueueKeyframe &&
        !tooFast;

      if (captureSyncCvKeyframe) {
        manualKeyframePendingRef.current = false;
        keyframeNeededRef.current = false;
      }

      const geoCounts = viewport.updateFromDepthFrame(
        depthFrame,
        cfg,
        captureSyncCvKeyframe,
        Boolean(currentGyro?.available)
      );

      if (captureSyncCvKeyframe) {
        lastContourFitRef.current = geoCounts.contourFitScore;
        if (geoCounts.contourRejectedCount > lastRejectedCountRef.current) {
          lastRejectedCountRef.current = geoCounts.contourRejectedCount;
          lastContourMismatchTimeRef.current = performance.now();
        } else {
          firstKeyframeCapturedRef.current = true;
          lastKeyframeTimeRef.current = now;
          engine.markKeyframeCaptured();
        }
      }

      fpsAccumulator += dt;
      frameCounter++;
      if (fpsAccumulator >= 0.5) {
        currentFps = Math.round(frameCounter / fpsAccumulator);
        fpsAccumulator = 0;
        frameCounter = 0;
      }

      setLatestFrame(depthFrame);
      setStats({
        livePoints: geoCounts.livePoints,
        accumulatedPoints: geoCounts.accumulatedPoints,
        voxelCount: geoCounts.voxelCount,
        keyframeCount: geoCounts.keyframeCount,
        trackedFeatures: depthFrame.features.length,
        fps: currentFps,
        parallaxScore: Math.round(depthFrame.parallaxEnergy * 100),
        cubeCellCount: geoCounts.cubeCellCount,
        contourCellCount: geoCounts.contourCellCount,
        alignmentResidualCm: geoCounts.alignmentResidualCm,
        contourFitScore: geoCounts.contourFitScore,
        contourAcceptedCount: geoCounts.contourAcceptedCount,
        contourRejectedCount: geoCounts.contourRejectedCount,
        droppedFastCount: droppedFastLocalRef.current + geoCounts.droppedFastCount,
        anchoredEdgeCount: geoCounts.anchoredEdgeCount,
        meshTriangleCount: geoCounts.meshTriangleCount,
        meshReductionPct: geoCounts.meshReductionPct,
        roomDimensions: geoCounts.roomDimensions,
      });
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [cameraState, isMobile]);

  useEffect(() => {
    return () => stopMediaStream();
  }, [stopMediaStream]);

  const handleRenderModeChange = (mode: RenderMode) => {
    setRenderMode(mode);
    setHasExportedOrSwitchedMode(true);
    viewportRef.current?.setRenderMode(mode);
  };

  const handleColorModeChange = (mode: ColorMode) => {
    setColorMode(mode);
    viewportRef.current?.setColorMode(mode);
  };

  const handleToggleTurntable = () => {
    setAutoTurntable((prev) => {
      const next = !prev;
      viewportRef.current?.setAutoTurntable(next);
      return next;
    });
  };

  const handleCameraPreset = (preset: CameraPreset) => {
    viewportRef.current?.setCameraPreset(preset, engineRef.current?.getPose());
  };

  const handleCaptureKeyframe = () => {
    manualKeyframePendingRef.current = true;
  };

  const handleClearSpace = () => {
    viewportRef.current?.clearAccumulatedSpace();
    engineRef.current?.resetTracking();
    faceGenRef.current?.reset();
    droppedFastLocalRef.current = 0;
    lastDropCountTimeRef.current = 0;
    firstKeyframeCapturedRef.current = false;
    lastFusedPoseRef.current = null;
    lastContourMismatchTimeRef.current = 0;
    lastContourFitRef.current = 0;
    lastRejectedCountRef.current = 0;
    gyroTrackerRef.current?.resetBaseline();
    const blank = Array(TOTAL_360_SECTORS).fill(false);
    sectors360Ref.current = blank;
    setSectors360(blank);
    setStats((s) => ({
      ...s,
      accumulatedPoints: 0,
      voxelCount: 0,
      keyframeCount: 0,
      cubeCellCount: 0,
      contourCellCount: 0,
      alignmentResidualCm: 0,
      contourFitScore: 0,
      contourAcceptedCount: 0,
      contourRejectedCount: 0,
      droppedFastCount: 0,
      anchoredEdgeCount: 0,
      meshTriangleCount: 0,
      meshReductionPct: 0,
      roomDimensions: null,
    }));
  };

  const handleToggleFaceGen = () => {
    const nextFace = !configRef.current.faceGenMode;
    setConfig((prev) => ({
      ...prev,
      faceGenMode: nextFace,
      scan360Type: nextFace ? 'none' : prev.scan360Type,
      mirrorWebcam: nextFace ? true : facingMode === 'user',
    }));
    viewportRef.current?.setFaceGenMode(nextFace);

    if (nextFace) {
      setRenderMode('mesh');
      viewportRef.current?.setRenderMode('mesh');
      if (facingMode !== 'user') {
        setFacingMode('user');
        setSelectedDeviceId('');
        if (cameraState === 'active') {
          void startWebcam({ facing: 'user' });
        }
      }
    } else {
      setFaceState((prev) => ({ ...prev, faceDetected: false }));
    }
  };

  const handlePruneNoise = () => {
    viewportRef.current?.pruneStrayNoise();
  };

  const handleRefineSpace = () => {
    viewportRef.current?.runGlobalRefinement();
  };

  const handleUndoKeyframe = () => {
    viewportRef.current?.undoLastKeyframe();
  };

  const handleResetPose = () => {
    engineRef.current?.resetTracking();
    gyroTrackerRef.current?.resetBaseline();
  };

  const handleRequestGyro = () => {
    void gyroTrackerRef.current?.requestAndStart().then((ok) => {
      if (ok) gyroTrackerRef.current?.resetBaseline();
    });
  };

  const handleSelect360Type = (type: 'room' | 'object') => {
    setConfig((prev) => {
      const isAlreadyActive = prev.scan360Type === type && prev.isScanningSpace;
      const nextType = isAlreadyActive ? 'none' : type;
      const nextScanning = !isAlreadyActive;
      if (nextScanning) {
        if ((viewportRef.current?.getCubeCellCount() ?? 0) === 0) {
          engineRef.current?.resetTracking();
          gyroTrackerRef.current?.resetBaseline();
        }
        const blank = Array(TOTAL_360_SECTORS).fill(false);
        sectors360Ref.current = blank;
        setSectors360(blank);
        if (isMobile) {
          void gyroTrackerRef.current?.requestAndStart();
        }
        if (type === 'object') {
          viewportRef.current?.setCameraPreset('object360');
        } else {
          viewportRef.current?.setCameraPreset('inside360');
        }
      }
      return {
        ...prev,
        faceGenMode: false,
        scan360Type: nextType,
        isScanningSpace: nextScanning,
      };
    });
  };

  const handleExportPLY = () => {
    if (!viewportRef.current) return;
    setHasExportedOrSwitchedMode(true);
    const blob = viewportRef.current.exportPLY();
    triggerBlobDownload(blob, `matrix-depth-field-scan-${Date.now()}.ply`);
  };

  const handleExportOBJ = () => {
    if (!viewportRef.current) return;
    setHasExportedOrSwitchedMode(true);
    const blob = viewportRef.current.exportOBJ();
    triggerBlobDownload(blob, `matrix-depth-field-mesh-${Date.now()}.obj`);
  };

  const handleExportCubeJSON = () => {
    if (!viewportRef.current) return;
    setHasExportedOrSwitchedMode(true);
    const blob = viewportRef.current.exportCubeSpaceJSON();
    triggerBlobDownload(blob, `matrix-depth-field-space-${Date.now()}.json`);
  };

  const handleExportSplat = () => {
    if (!viewportRef.current) return;
    setHasExportedOrSwitchedMode(true);
    const blob = viewportRef.current.exportSplat();
    triggerBlobDownload(blob, `matrix-depth-field-${Date.now()}.splat`);
  };

  const handleSelectDevice = (id: string) => {
    setSelectedDeviceId(id);
    if (cameraState === 'active') {
      void startWebcam({ deviceId: id });
    }
  };

  const handleFacingModeChange = (nextMode: CameraFacingMode) => {
    setFacingMode(nextMode);
    setSelectedDeviceId('');
    setConfig((prev) => ({ ...prev, mirrorWebcam: nextMode === 'user' }));
    if (cameraState === 'active') {
      void startWebcam({ facing: nextMode });
    }
  };

  const isFeedActive = cameraState === 'active' || cameraState === 'calibration';
  const totalPoints = stats.accumulatedPoints > 0 ? stats.accumulatedPoints : stats.livePoints;
  const covered360Count = sectors360.filter(Boolean).length;
  const is360Completed = covered360Count >= TOTAL_360_SECTORS;

  // Step-by-step progression: each completed step is removed automatically
  const remainingSteps = config.faceGenMode
    ? ([
        !isFeedActive && {
          num: '01',
          title: 'Start camera for 3D Face Gen',
          detail: 'Click Start Webcam below to sculpt a 478-landmark 3D face mesh.',
        },
        isFeedActive &&
          !faceState.faceDetected && {
            num: '02',
            title: 'Face the camera squarely',
            detail: 'MediaPipe Face Landmarker builds an 854-triangle mesh with live expressions.',
          },
      ].filter(Boolean) as { num: string; title: string; detail: string }[])
    : ([
        !isFeedActive && {
          num: '01',
          title: 'Connect your camera (or test with Demo Scene)',
          detail: 'Pick Back or Front camera below and tap Enable Webcam.',
        },
        !config.isScanningSpace && stats.keyframeCount === 0 && {
          num: '02',
          title: 'Start scanning space',
          detail: 'Click Scan Space or 360° Scan in the bottom dock to activate tracking.',
        },
        stats.keyframeCount < 2 && {
          num: '03',
          title: 'Slowly sweep your camera',
          detail: 'Keep the status 🟢 steady while turning — fast blurred frames are dropped automatically.',
        },
        !hasExportedOrSwitchedMode && {
          num: '04',
          title: 'Inspect & export unified 3D .OBJ',
          detail: 'Drag to orbit, click Deduplicate & Reduce, or download one connected .OBJ mesh.',
        },
      ].filter(Boolean) as { num: string; title: string; detail: string }[]);

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#080a0f] select-none">
      {/* Hidden video element feeding the vision engine */}
      <video
        ref={videoRef}
        playsInline
        muted
        className="pointer-events-none fixed -left-[9999px] h-1 w-1 opacity-0"
      />

      {/* Full-viewport 3D WebGL Spatial Canvas */}
      <div ref={mountRef} className="absolute inset-0 h-full w-full" />

      {/* Top-Left Brand Wordmark, App Icon & Quiet Tabular Spatial Readout */}
      <header className="pointer-events-none fixed top-4 left-5 z-20 flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-3">
          <div className="pointer-events-auto flex items-center gap-2.5">
            <img
              src="/icon-512x512.png"
              alt="matrix-depth-field"
              width={28}
              height={28}
              referrerPolicy="no-referrer"
              className="h-7 w-7 rounded-lg border border-white/10 object-cover shrink-0"
            />
            <h1 className="text-lg font-semibold tracking-tight text-slate-100 whitespace-nowrap">
              matrix-depth-field
            </h1>
            <button
              type="button"
              onClick={() => setAboutOpen(true)}
              className="flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2 py-1 text-[11px] font-medium text-slate-300 transition-colors hover:bg-white/10 hover:text-white whitespace-nowrap shrink-0"
              title="About matrix-depth-field & credits"
            >
              <Info className="h-3 w-3 text-cyan-400" />
              <span>About</span>
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400 font-mono-tabular">
            {config.faceGenMode ? (
              <>
                <span className="text-fuchsia-300 font-medium">
                  Face Gen (MediaPipe)
                </span>
                <span aria-hidden="true">·</span>
                <span>
                  {faceState.faceDetected
                    ? `${faceState.landmarkCount} landmarks · ${faceState.triangleCount} tris · ${faceState.expression}`
                    : faceState.status === 'loading'
                    ? 'Loading FaceLandmarker...'
                    : 'Waiting for face'}
                </span>
                {isFeedActive && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>{stats.fps} fps</span>
                  </>
                )}
              </>
            ) : (
              <>
                <span>
                  {stats.cubeCellCount > 0
                    ? `${stats.cubeCellCount.toLocaleString()} cubes`
                    : `${totalPoints.toLocaleString()} pts`}
                </span>
                {stats.meshTriangleCount > 0 && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="text-emerald-300">
                      {stats.meshTriangleCount.toLocaleString()} tris
                      {stats.meshReductionPct > 0 ? ` (-${stats.meshReductionPct}% dupes)` : ''}
                    </span>
                  </>
                )}
                {stats.contourCellCount > 0 && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="text-cyan-300/90">
                      {stats.contourCellCount.toLocaleString()} edges
                    </span>
                  </>
                )}
                {(stats.anchoredEdgeCount > 0 || stats.contourFitScore > 0) && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span
                      className={
                        stats.contourFitScore >= Math.round(config.minContourFit * 100)
                          ? 'text-emerald-300'
                          : 'text-rose-300'
                      }
                    >
                      Fit {stats.contourFitScore}% · {stats.anchoredEdgeCount.toLocaleString()} anchors
                      {stats.contourRejectedCount > 0 ? ` · ${stats.contourRejectedCount} rejected` : ''}
                    </span>
                  </>
                )}
                {stats.droppedFastCount > 0 && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="text-amber-300">
                      {stats.droppedFastCount} fast dropped
                    </span>
                  </>
                )}
                {config.edgesOnlyMode && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="text-cyan-300">Edges Only</span>
                  </>
                )}
                {stats.roomDimensions && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>
                      {stats.roomDimensions.width.toFixed(1)}×{stats.roomDimensions.height.toFixed(1)}×{stats.roomDimensions.depth.toFixed(1)}m
                    </span>
                  </>
                )}
                <span aria-hidden="true">·</span>
                <span>{stats.keyframeCount} keyframes</span>
                {isFeedActive && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>{stats.fps} fps</span>
                    {config.useNeuralDepth && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span
                          className={
                            neuralDepth.status === 'ready'
                              ? 'text-emerald-300'
                              : 'text-amber-300/90'
                          }
                        >
                          {neuralDepth.status === 'ready'
                            ? `Neural-MVS (${neuralDepth.backend})${
                                stats.alignmentResidualCm > 0
                                  ? ` · ICP ${stats.alignmentResidualCm.toFixed(1)}cm`
                                  : ''
                              }`
                            : neuralDepth.status === 'loading'
                            ? `AI Loading ${neuralDepth.progress}%`
                            : 'CV Depth'}
                        </span>
                      </>
                    )}
                  </>
                )}
              </>
            )}
          </div>
        </div>

        {/* Live Camera Position & Velocity Indicator (🟢 / 🔴) */}
        {isFeedActive && (isMobile || config.isScanningSpace || config.faceGenMode) && (
          <div className="flex items-center gap-2 text-xs font-medium">
            <span aria-hidden="true">{trackingHealth.emoji}</span>
            <span
              className={
                trackingHealth.status === 'good'
                  ? 'text-emerald-300'
                  : 'text-rose-300'
              }
            >
              {trackingHealth.message}
            </span>
          </div>
        )}

        {/* Active 3D Eraser Calibration Hint */}
        {config.eraserActive && (
          <div className="text-xs font-medium text-rose-300">
            Eraser active ({config.eraserRadius.toFixed(2)}m sphere) — drag across 3D space to remove stray cubes
          </div>
        )}

        {/* Camera Error / Permission Notice */}
        {errorMessage && (
          <div className="pointer-events-auto flex max-w-sm items-start justify-between gap-2 rounded-lg border border-rose-500/30 bg-[#0b0f17]/95 px-3 py-2 text-xs text-rose-200 shadow-lg">
            <span>{errorMessage}</span>
            <button
              type="button"
              onClick={() => setErrorMessage(null)}
              aria-label="Dismiss error"
              className="text-rose-300 hover:text-white shrink-0"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Progressive Step-by-Step Guide while feed is active */}
        {isFeedActive && !guideHidden && remainingSteps.length > 0 && (
          <div className="pointer-events-auto max-w-xs rounded-lg border border-white/10 bg-[#0b0f17]/90 p-3 shadow-lg">
            <div className="flex items-center justify-between gap-3">
              <span className="text-xs font-semibold text-cyan-300">
                Next Step ({remainingSteps[0].num})
              </span>
              <button
                type="button"
                onClick={() => setGuideHidden(true)}
                className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-slate-400 hover:bg-white/5 hover:text-slate-200 whitespace-nowrap shrink-0"
              >
                <X className="h-3 w-3" />
                <span>Hide</span>
              </button>
            </div>
            <p className="mt-1 text-xs font-medium text-slate-100">
              {remainingSteps[0].title}
            </p>
            <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">
              {remainingSteps[0].detail}
            </p>
          </div>
        )}
      </header>

      {/* 360-Degree Sector Coverage Ring */}
      {isFeedActive && !config.faceGenMode && config.scan360Type !== 'none' && (
        <PanoramaRingOverlay
          mode={config.scan360Type}
          sectors={sectors360}
          currentSector={currentSector360}
          coveredCount={covered360Count}
          completed={is360Completed}
        />
      )}

      {/* Top-Right Collapsible Optical Flow / Depth Viewfinder */}
      <ViewfinderOverlay frame={latestFrame} active={isFeedActive && !config.faceGenMode} />

      {/* About & Architecture Credits Modal */}
      <AboutModal open={aboutOpen} onClose={() => setAboutOpen(false)} />

      {/* WebGL Context Lost Notice */}
      {contextLost && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#080a0f]/90 p-4">
          <div className="rounded-xl border border-white/10 bg-[#0b0f17] px-6 py-4 text-sm text-slate-200">
            WebGL graphics context paused. Restoring 3D spatial viewport...
          </div>
        </div>
      )}

      {/* Unified Collapsible Bottom Control Dock */}
      <ControlDock
        cameraState={cameraState}
        facingMode={facingMode}
        onFacingModeChange={handleFacingModeChange}
        isMobile={isMobile}
        gyroReading={gyroReading}
        onRequestGyro={handleRequestGyro}
        devices={devices}
        selectedDeviceId={selectedDeviceId}
        onSelectDevice={handleSelectDevice}
        onStartWebcam={() => void startWebcam({ facing: facingMode })}
        onStopWebcam={stopFeed}
        onStartCalibration={startCalibrationRig}
        renderMode={renderMode}
        onRenderModeChange={handleRenderModeChange}
        colorMode={colorMode}
        onColorModeChange={handleColorModeChange}
        config={config}
        onConfigChange={(patch) => setConfig((prev) => ({ ...prev, ...patch }))}
        onToggleFaceGen={handleToggleFaceGen}
        faceState={faceState}
        onSelect360Type={handleSelect360Type}
        onCaptureKeyframe={handleCaptureKeyframe}
        onClearSpace={handleClearSpace}
        onResetPose={handleResetPose}
        onCameraPreset={handleCameraPreset}
        autoTurntable={autoTurntable}
        onToggleTurntable={handleToggleTurntable}
        onExportPLY={handleExportPLY}
        onExportOBJ={handleExportOBJ}
        onExportSplat={handleExportSplat}
        onExportCubeJSON={handleExportCubeJSON}
        onPruneNoise={handlePruneNoise}
        onRefineSpace={handleRefineSpace}
        onUndoKeyframe={handleUndoKeyframe}
        neuralDepth={neuralDepth}
        hasData={totalPoints > 0 || stats.cubeCellCount > 0 || faceState.faceDetected}
      />
    </div>
  );
}
