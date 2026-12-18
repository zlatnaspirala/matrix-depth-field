import { useState } from 'react';
import {
  Box,
  Camera,
  ChevronDown,
  ChevronUp,
  Compass,
  Download,
  Eraser,
  FileJson,
  Pause,
  Play,
  Plus,
  RotateCw,
  Scan,
  ScanFace,
  ScanLine,
  SlidersHorizontal,
  Sparkles,
  SwitchCamera,
  Trash2,
  Undo2,
  VideoOff,
} from 'lucide-react';
import type {
  CameraFacingMode,
  CameraSourceState,
  ColorMode,
  FaceGenState,
  GyroReading,
  NeuralDepthState,
  RenderMode,
  ScanConfig,
  VideoDeviceOption,
} from '../types/scanner';
import type { CameraPreset } from '../scene/SpatialViewport';

interface ControlDockProps {
  cameraState: CameraSourceState;
  facingMode: CameraFacingMode;
  onFacingModeChange: (mode: CameraFacingMode) => void;
  isMobile: boolean;
  gyroReading: GyroReading;
  onRequestGyro: () => void;
  devices: VideoDeviceOption[];
  selectedDeviceId: string;
  onSelectDevice: (id: string) => void;
  onStartWebcam: () => void;
  onStopWebcam: () => void;
  onStartCalibration: () => void;
  renderMode: RenderMode;
  onRenderModeChange: (mode: RenderMode) => void;
  colorMode: ColorMode;
  onColorModeChange: (mode: ColorMode) => void;
  config: ScanConfig;
  onConfigChange: (patch: Partial<ScanConfig>) => void;
  onToggleFaceGen: () => void;
  faceState: FaceGenState;
  onSelect360Type: (type: 'room' | 'object') => void;
  onCaptureKeyframe: () => void;
  onClearSpace: () => void;
  onResetPose: () => void;
  onCameraPreset: (preset: CameraPreset) => void;
  autoTurntable: boolean;
  onToggleTurntable: () => void;
  onExportPLY: () => void;
  onExportOBJ: () => void;
  onExportSplat: () => void;
  onExportCubeJSON: () => void;
  onPruneNoise: () => void;
  onRefineSpace: () => void;
  onUndoKeyframe: () => void;
  neuralDepth: NeuralDepthState;
  hasData: boolean;
}

export function ControlDock({
  cameraState,
  facingMode,
  onFacingModeChange,
  isMobile,
  gyroReading,
  onRequestGyro,
  devices,
  selectedDeviceId,
  onSelectDevice,
  onStartWebcam,
  onStopWebcam,
  onStartCalibration,
  renderMode,
  onRenderModeChange,
  colorMode,
  onColorModeChange,
  config,
  onConfigChange,
  onToggleFaceGen,
  faceState,
  onSelect360Type,
  onCaptureKeyframe,
  onClearSpace,
  onResetPose,
  onCameraPreset,
  autoTurntable,
  onToggleTurntable,
  onExportPLY,
  onExportOBJ,
  onExportSplat,
  onExportCubeJSON,
  onPruneNoise,
  onRefineSpace,
  onUndoKeyframe,
  neuralDepth,
  hasData,
}: ControlDockProps) {
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [activeTab, setActiveTab] = useState<'scan' | 'tune' | 'eraser' | 'export'>('scan');

  const isRunning = cameraState === 'active' || cameraState === 'calibration';

  return (
    <div
      className={`fixed bottom-4 left-1/2 z-30 -translate-x-1/2 transition-transform duration-200 ease-out ${
        dockCollapsed ? 'translate-y-[calc(100%-36px)]' : 'translate-y-0'
      }`}
      style={{ width: 'min(940px, 95vw)' }}
    >
      {/* Collapse handle */}
      <div className="mb-1.5 flex justify-center">
        <button
          type="button"
          onClick={() => setDockCollapsed((v) => !v)}
          className="flex items-center gap-1.5 rounded-t-lg border border-b-0 border-white/10 bg-[#0b0f17]/95 px-3 py-1 text-xs font-medium text-slate-300 hover:text-white whitespace-nowrap shrink-0"
        >
          {dockCollapsed ? (
            <>
              <ChevronUp className="h-3.5 w-3.5" />
              <span>Show Controls</span>
            </>
          ) : (
            <>
              <ChevronDown className="h-3.5 w-3.5" />
              <span>Hide Controls</span>
            </>
          )}
        </button>
      </div>

      {/* Main Dock Container */}
      <div className="rounded-xl border border-white/10 bg-[#0b0f17]/95 p-3 shadow-2xl">
        {/* Top Row: Primary Action & Mode Switchers */}
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          {/* Camera & Sweep Controls */}
          <div className="flex flex-wrap items-center gap-2">
            {!isRunning ? (
              <button
                type="button"
                onClick={onStartWebcam}
                className="flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 whitespace-nowrap shrink-0"
              >
                <Camera className="h-3.5 w-3.5" />
                <span>Start Webcam</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={onStopWebcam}
                className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 whitespace-nowrap shrink-0"
              >
                <VideoOff className="h-3.5 w-3.5" />
                <span>Stop Feed</span>
              </button>
            )}

            {!isRunning && (
              <button
                type="button"
                onClick={onStartCalibration}
                title="Run a virtual 3D calibration scene without a physical camera"
                className="rounded-lg border border-white/10 bg-white/5 px-3 py-2 text-xs font-medium text-slate-300 transition-colors hover:bg-white/10 whitespace-nowrap shrink-0"
              >
                Demo Scene
              </button>
            )}

            <button
              type="button"
              onClick={() =>
                onFacingModeChange(facingMode === 'environment' ? 'user' : 'environment')
              }
              title={`Switch to ${facingMode === 'environment' ? 'front' : 'back'} camera`}
              className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 whitespace-nowrap shrink-0"
            >
              <SwitchCamera className="h-3.5 w-3.5 text-cyan-400" />
              <span>{facingMode === 'environment' ? 'Back Cam' : 'Front Cam'}</span>
            </button>

            <button
              type="button"
              onClick={onToggleFaceGen}
              title="3D Face Gen powered by MediaPipe Face Landmarker (478 landmarks, 854 triangles, live expressions)"
              className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                config.faceGenMode
                  ? 'border-fuchsia-400/65 bg-fuchsia-500/20 text-fuchsia-200'
                  : 'border-white/15 bg-white/5 text-slate-200 hover:bg-white/10'
              }`}
            >
              <ScanFace className="h-3.5 w-3.5 text-fuchsia-300" />
              <span>{config.faceGenMode ? 'Face Gen On' : 'Face Gen'}</span>
            </button>

            {!config.faceGenMode && (
              <button
                type="button"
                onClick={() => onConfigChange({ edgesOnlyMode: !config.edgesOnlyMode })}
                title="Test mode: reconstruct and render only wall edges, room corners, and lights"
                className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                  config.edgesOnlyMode
                    ? 'border-cyan-400/60 bg-cyan-500/20 text-cyan-200'
                    : 'border-white/15 bg-white/5 text-slate-300 hover:bg-white/10'
                }`}
              >
                <ScanLine className="h-3.5 w-3.5 text-cyan-400" />
                <span>{config.edgesOnlyMode ? 'Edges Only On' : 'Edges Only'}</span>
              </button>
            )}

            {isRunning && !config.faceGenMode && (
              <>
                <button
                  type="button"
                  onClick={() =>
                    onConfigChange({
                      isScanningSpace: !config.isScanningSpace,
                      scan360Type: config.isScanningSpace ? 'none' : config.scan360Type,
                    })
                  }
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                    config.isScanningSpace && config.scan360Type === 'none'
                      ? 'bg-amber-500/20 text-amber-300 border border-amber-400/30'
                      : 'bg-cyan-500 text-slate-950 hover:bg-cyan-400'
                  }`}
                >
                  {config.isScanningSpace && config.scan360Type === 'none' ? (
                    <>
                      <Pause className="h-3.5 w-3.5" />
                      <span>Pause Sweep</span>
                    </>
                  ) : (
                    <>
                      <Play className="h-3.5 w-3.5" />
                      <span>Scan Space</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => onSelect360Type('room')}
                  className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                    config.scan360Type === 'room' && config.isScanningSpace
                      ? 'border-cyan-400/50 bg-cyan-500/25 text-cyan-200'
                      : 'border-white/15 bg-white/5 text-slate-200 hover:bg-white/10'
                  }`}
                >
                  <Scan className="h-3.5 w-3.5 text-cyan-400" />
                  <span>{config.scan360Type === 'room' && config.isScanningSpace ? 'Stop Room' : '360° Room'}</span>
                </button>

                <button
                  type="button"
                  onClick={() => onSelect360Type('object')}
                  className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                    config.scan360Type === 'object' && config.isScanningSpace
                      ? 'border-emerald-400/50 bg-emerald-500/25 text-emerald-200'
                      : 'border-white/15 bg-white/5 text-slate-200 hover:bg-white/10'
                  }`}
                >
                  <Box className="h-3.5 w-3.5 text-emerald-400" />
                  <span>{config.scan360Type === 'object' && config.isScanningSpace ? 'Stop Object' : '360° Object'}</span>
                </button>

                {isMobile && gyroReading.permissionState !== 'unsupported' && (
                  <button
                    type="button"
                    onClick={onRequestGyro}
                    className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      gyroReading.available
                        ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300'
                        : 'border-white/15 bg-white/5 text-slate-200 hover:bg-white/10'
                    }`}
                  >
                    <Compass className="h-3.5 w-3.5" />
                    <span>{gyroReading.available ? 'Gyro On' : 'Enable Gyro'}</span>
                  </button>
                )}

                <button
                  type="button"
                  onClick={onCaptureKeyframe}
                  className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 whitespace-nowrap shrink-0"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>Capture Frame</span>
                </button>
              </>
            )}

            {hasData && !config.faceGenMode && (
              <>
                <button
                  type="button"
                  onClick={onRefineSpace}
                  className="flex items-center gap-1.5 rounded-lg border border-cyan-400/30 bg-cyan-500/10 px-2.5 py-2 text-xs font-medium text-cyan-200 transition-colors hover:bg-cyan-500/20 whitespace-nowrap shrink-0"
                  title="Remove overlapping duplicate wall shells, reduce flat planar faces, and connect into one unified mesh"
                >
                  <Sparkles className="h-3.5 w-3.5 text-cyan-300" />
                  <span>Deduplicate & Reduce</span>
                </button>

                <button
                  type="button"
                  onClick={() => onConfigChange({ eraserActive: !config.eraserActive })}
                  className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    config.eraserActive
                      ? 'border-rose-400/50 bg-rose-500/20 text-rose-200'
                      : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'
                  }`}
                  title="Toggle 3D sphere brush eraser"
                >
                  <Eraser className="h-3.5 w-3.5" />
                  <span>{config.eraserActive ? 'Eraser On' : 'Eraser'}</span>
                </button>

                <button
                  type="button"
                  onClick={onClearSpace}
                  className="flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/5 px-2.5 py-2 text-xs font-medium text-slate-300 transition-colors hover:bg-rose-500/15 hover:text-rose-300 whitespace-nowrap shrink-0"
                  title="Clear accumulated 3D space"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>Clear</span>
                </button>
              </>
            )}
          </div>

          {/* Dock Section Tabs */}
          <div className="flex items-center gap-1 rounded-lg bg-white/5 p-1">
            <button
              type="button"
              onClick={() => setActiveTab('scan')}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'scan'
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              View & Mesh
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('tune')}
              className={`flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'tune'
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <SlidersHorizontal className="h-3 w-3" />
              <span>Depth Tuning</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('eraser')}
              className={`flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'eraser'
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Eraser className="h-3 w-3" />
              <span>Eraser</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('export')}
              className={`flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'export'
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Download className="h-3 w-3" />
              <span>Export</span>
            </button>
          </div>
        </div>

        {/* Contextual Face Gen Studio Strip when Face Gen mode is active */}
        {config.faceGenMode && (
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-fuchsia-400/25 bg-fuchsia-500/[0.08] px-3 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="font-semibold text-fuchsia-200">
                MediaPipe 3D Face Gen
              </span>
              <span className="text-slate-400 font-mono-tabular">
                {faceState.status === 'loading'
                  ? 'Loading FaceLandmarker WASM...'
                  : faceState.status === 'error'
                  ? faceState.message || 'Face model failed to load'
                  : faceState.faceDetected
                  ? `${faceState.landmarkCount} landmarks · ${faceState.triangleCount} triangles · ${faceState.expression}`
                  : isRunning
                  ? 'Center your face in front of the camera'
                  : 'Click Start Webcam to generate 3D face'}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onCameraPreset('face')}
                className="rounded-md border border-fuchsia-400/35 bg-fuchsia-500/15 px-2.5 py-1 text-[11px] font-medium text-fuchsia-200 hover:bg-fuchsia-500/25 whitespace-nowrap"
              >
                Center Face
              </button>
              <button
                type="button"
                disabled={!faceState.faceDetected}
                onClick={onExportOBJ}
                className="flex items-center gap-1 rounded-md border border-fuchsia-400/35 bg-fuchsia-500/20 px-2.5 py-1 text-[11px] font-semibold text-fuchsia-100 hover:bg-fuchsia-500/30 disabled:opacity-40 whitespace-nowrap"
              >
                <Download className="h-3 w-3" />
                <span>Export Face .OBJ</span>
              </button>
            </div>
          </div>
        )}

        {/* Bottom Contextual Row */}
        <div className="mt-3 border-t border-white/10 pt-2.5">
          {activeTab === 'scan' && (
            <div className="flex flex-wrap items-center justify-between gap-3">
              {/* Geometry Representation */}
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-400 whitespace-nowrap">Geometry</span>
                <div className="flex items-center gap-1 rounded-lg bg-white/5 p-1">
                  {(['splats', 'voxels', 'mesh', 'points', 'wireframe'] as RenderMode[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => onRenderModeChange(m)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition-colors whitespace-nowrap shrink-0 ${
                        renderMode === m
                          ? 'bg-cyan-500/20 text-cyan-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {m === 'splats'
                        ? 'Splats'
                        : m === 'voxels'
                        ? 'Cubes'
                        : m === 'wireframe'
                        ? 'Wire'
                        : m}
                    </button>
                  ))}
                </div>
              </div>

              {/* Color Shader */}
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-400 whitespace-nowrap">Shading</span>
                <div className="flex items-center gap-1 rounded-lg bg-white/5 p-1">
                  {(
                    [
                      { id: 'rgb', label: 'True RGB' },
                      { id: 'depth', label: 'Depth' },
                      { id: 'normals', label: 'Normals' },
                    ] as { id: ColorMode; label: string }[]
                  ).map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => onColorModeChange(c.id)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        colorMode === c.id
                          ? 'bg-cyan-500/20 text-cyan-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {c.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Camera Angles */}
              <div className="flex flex-wrap items-center gap-1.5">
                {(config.faceGenMode
                  ? (['face', 'front', 'isometric'] as CameraPreset[])
                  : (['isometric', 'front', 'top', 'pov', 'inside360', 'object360'] as CameraPreset[])
                ).map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => onCameraPreset(preset)}
                    className="rounded-md border border-white/10 bg-white/5 px-2.5 py-1 text-xs font-medium capitalize text-slate-300 transition-colors hover:bg-white/10 whitespace-nowrap shrink-0"
                  >
                    {preset === 'pov'
                      ? 'Cam POV'
                      : preset === 'inside360'
                      ? 'Inside 360°'
                      : preset === 'object360'
                      ? 'Object 360°'
                      : preset === 'face'
                      ? 'Face 3/4'
                      : preset}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={onToggleTurntable}
                  className={`flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    autoTurntable
                      ? 'border-cyan-400/40 bg-cyan-500/20 text-cyan-300'
                      : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'
                  }`}
                >
                  <RotateCw className="h-3 w-3" />
                  <span>Orbit</span>
                </button>
              </div>
            </div>
          )}

          {activeTab === 'tune' && (
            <div className="flex flex-col gap-2.5">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-2">
                <div className="flex flex-wrap items-center gap-4">
                  <label className="flex items-center gap-2 text-xs font-medium text-slate-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.useNeuralDepth}
                      onChange={(e) =>
                        onConfigChange({ useNeuralDepth: e.target.checked })
                      }
                      className="h-3.5 w-3.5 accent-cyan-400"
                    />
                    <span>Neural-MVS Depth (Depth Anything V2 + ICP)</span>
                  </label>
                  <label className="flex items-center gap-2 text-xs font-medium text-slate-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.requireContourFit}
                      onChange={(e) =>
                        onConfigChange({ requireContourFit: e.target.checked })
                      }
                      className="h-3.5 w-3.5 accent-emerald-400"
                    />
                    <span>Contour Fit Gate</span>
                  </label>
                  <label className="flex items-center gap-2 text-xs font-medium text-slate-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.edgesOnlyMode}
                      onChange={(e) =>
                        onConfigChange({ edgesOnlyMode: e.target.checked })
                      }
                      className="h-3.5 w-3.5 accent-cyan-400"
                    />
                    <span>Edges Only (Walls & Lights)</span>
                  </label>
                </div>
                <span className="text-[11px] text-slate-400 font-mono-tabular">
                  {!config.useNeuralDepth
                    ? 'Geometric CV active'
                    : neuralDepth.status === 'ready'
                    ? `Active (${neuralDepth.backend.toUpperCase()}) · ${neuralDepth.latencyMs || 'ready'}ms${
                        neuralDepth.alignmentResidualCm
                          ? ` · ICP ${neuralDepth.alignmentResidualCm}cm`
                          : ''
                      }`
                    : neuralDepth.status === 'loading'
                    ? `Loading AI Depth ${neuralDepth.progress}%...`
                    : neuralDepth.status === 'error'
                    ? 'CV fallback active'
                    : 'Waiting for feed'}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-5 gap-y-2.5 sm:grid-cols-3 lg:grid-cols-7">
              <label className="flex flex-col gap-1">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span>Depth Relief</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {config.depthScale.toFixed(2)}x
                  </span>
                </div>
                <input
                  type="range"
                  min="0.4"
                  max="2.2"
                  step="0.05"
                  value={config.depthScale}
                  onChange={(e) =>
                    onConfigChange({ depthScale: parseFloat(e.target.value) })
                  }
                  className="spatial-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span>Point Size</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {config.pointSize.toFixed(1)}px
                  </span>
                </div>
                <input
                  type="range"
                  min="1.5"
                  max="7.0"
                  step="0.2"
                  value={config.pointSize}
                  onChange={(e) =>
                    onConfigChange({ pointSize: parseFloat(e.target.value) })
                  }
                  className="spatial-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span>Grid Step</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {config.densityStep}px
                  </span>
                </div>
                <input
                  type="range"
                  min="1"
                  max="4"
                  step="1"
                  value={config.densityStep}
                  onChange={(e) =>
                    onConfigChange({ densityStep: parseInt(e.target.value, 10) })
                  }
                  className="spatial-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span>Cube Size</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {config.cubeSize.toFixed(3)}m
                  </span>
                </div>
                <input
                  type="range"
                  min="0.025"
                  max="0.14"
                  step="0.005"
                  value={config.cubeSize}
                  onChange={(e) =>
                    onConfigChange({ cubeSize: parseFloat(e.target.value) })
                  }
                  className="spatial-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span>Parallax Fusion</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {Math.round(config.parallaxWeight * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={config.parallaxWeight}
                  onChange={(e) =>
                    onConfigChange({ parallaxWeight: parseFloat(e.target.value) })
                  }
                  className="spatial-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span>Object Cutoff</span>
                  <span className="font-mono-tabular text-emerald-300">
                    {Math.round(config.objectDepthCutoff * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="0.75"
                  step="0.03"
                  value={config.objectDepthCutoff}
                  onChange={(e) =>
                    onConfigChange({ objectDepthCutoff: parseFloat(e.target.value) })
                  }
                  className="spatial-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span>Min Edge Fit</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {Math.round(config.minContourFit * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min="0.35"
                  max="0.85"
                  step="0.05"
                  value={config.minContourFit}
                  onChange={(e) =>
                    onConfigChange({ minContourFit: parseFloat(e.target.value) })
                  }
                  className="spatial-slider w-full"
                />
              </label>
              </div>
            </div>
          )}

          {activeTab === 'eraser' && (
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => onConfigChange({ eraserActive: !config.eraserActive })}
                  className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                    config.eraserActive
                      ? 'border-rose-400/50 bg-rose-500/20 text-rose-200'
                      : 'border-white/15 bg-white/5 text-slate-200 hover:bg-white/10'
                  }`}
                >
                  <Eraser className="h-3.5 w-3.5" />
                  <span>{config.eraserActive ? '3D Brush Active' : '3D Brush Eraser'}</span>
                </button>

                <label className="flex items-center gap-2.5 text-xs text-slate-300">
                  <span className="whitespace-nowrap">Brush Size</span>
                  <input
                    type="range"
                    min="0.15"
                    max="1.0"
                    step="0.05"
                    value={config.eraserRadius}
                    onChange={(e) =>
                      onConfigChange({ eraserRadius: parseFloat(e.target.value) })
                    }
                    className="spatial-slider w-24"
                  />
                  <span className="font-mono-tabular text-rose-300">
                    {config.eraserRadius.toFixed(2)}m
                  </span>
                </label>

                <button
                  type="button"
                  disabled={!hasData}
                  onClick={onPruneNoise}
                  className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 disabled:opacity-40 whitespace-nowrap shrink-0"
                  title="Remove isolated single-hit noise cubes"
                >
                  <Sparkles className="h-3.5 w-3.5 text-amber-300" />
                  <span>Prune Stray Noise</span>
                </button>

                <button
                  type="button"
                  disabled={!hasData}
                  onClick={onUndoKeyframe}
                  className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 disabled:opacity-40 whitespace-nowrap shrink-0"
                  title="Undo last captured keyframe"
                >
                  <Undo2 className="h-3.5 w-3.5 text-cyan-300" />
                  <span>Undo Last Frame</span>
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer whitespace-nowrap">
                  <input
                    type="checkbox"
                    checked={config.showRoomBounds}
                    onChange={(e) =>
                      onConfigChange({ showRoomBounds: e.target.checked })
                    }
                    className="h-3.5 w-3.5 accent-cyan-400"
                  />
                  <span>Room Bounds & Edges</span>
                </label>

                <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer whitespace-nowrap">
                  <input
                    type="checkbox"
                    checked={config.showCameraPath}
                    onChange={(e) =>
                      onConfigChange({ showCameraPath: e.target.checked })
                    }
                    className="h-3.5 w-3.5 accent-amber-400"
                  />
                  <span>Gyro Cam Path</span>
                </label>
              </div>
            </div>
          )}

          {activeTab === 'export' && (
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-3">
                {devices.length > 0 && (
                  <label className="flex items-center gap-2 text-xs text-slate-300">
                    <span>Camera</span>
                    <select
                      value={selectedDeviceId}
                      onChange={(e) => onSelectDevice(e.target.value)}
                      className="rounded-md border border-white/10 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-400"
                    >
                      {devices.map((d) => (
                        <option key={d.deviceId} value={d.deviceId}>
                          {d.label}
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.mirrorWebcam}
                    onChange={(e) =>
                      onConfigChange({ mirrorWebcam: e.target.checked })
                    }
                    className="h-3.5 w-3.5 accent-cyan-400"
                  />
                  <span>Mirror Feed</span>
                </label>

                <button
                  type="button"
                  onClick={onResetPose}
                  className="rounded-md border border-white/10 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-white/10 whitespace-nowrap shrink-0"
                >
                  Recenter Origin
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={!hasData}
                  onClick={onExportSplat}
                  className="flex items-center gap-1.5 rounded-lg border border-emerald-400/35 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 transition-colors hover:bg-emerald-500/25 disabled:opacity-40 whitespace-nowrap shrink-0"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download .SPLAT</span>
                </button>
                <button
                  type="button"
                  disabled={!hasData}
                  onClick={onExportPLY}
                  className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-100 transition-colors hover:bg-white/10 disabled:opacity-40 whitespace-nowrap shrink-0"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download PLY</span>
                </button>
                <button
                  type="button"
                  disabled={!hasData}
                  onClick={onExportOBJ}
                  className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-100 transition-colors hover:bg-white/10 disabled:opacity-40 whitespace-nowrap shrink-0"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download OBJ</span>
                </button>
                <button
                  type="button"
                  disabled={!hasData}
                  onClick={onExportCubeJSON}
                  className="flex items-center gap-1.5 rounded-lg border border-cyan-400/30 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 transition-colors hover:bg-cyan-500/20 disabled:opacity-40 whitespace-nowrap shrink-0"
                >
                  <FileJson className="h-3.5 w-3.5" />
                  <span>Download JSON</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
