<p align="center">
  <img src="./public/icon-512x512.png" alt="matrix-depth-field 512x512 icon" width="128" height="128" />
</p>

<h1 align="center">matrix-depth-field</h1>

<p align="center">
  <strong>Real-time, camera-only 3D Space Scanner & Neural-MVS Gaussian Splatting Engine in the Browser</strong>
</p>

<p align="center">
  <em>100% client-side WebGL2 · WebGPU · WebAssembly — zero video uploaded, zero backend server required.</em>
</p>

---

## Overview

**matrix-depth-field** turns an ordinary desktop webcam or smartphone camera (optionally fused with mobile gyroscope telemetry) into a real-time **Neural-MVS 3D spatial scanner**. Rather than treating monocular depth frames as disconnected, unaligned point clouds, **matrix-depth-field** synthesizes the architectural breakthroughs of the leading open-source 3D vision pipelines into a unified browser-native reconstruction system:

- **Depth Anything V2** — High-detail monocular relative disparity inference running locally inside a background Web Worker (`WebGPU fp16` with automatic quantized `WASM q8` fallback).
- **MUSt3R** — Shared global coordinate frame philosophy and real-time 6-DoF **Point-to-Plane ICP** pose registration against the persistent 3D map.
- **COLMAP** — Exact pinhole camera kinematics, outlier-trimmed Lucas-Kanade visual odometry, flying-pixel depth-silhouette filtering, and grazing-angle rejection.
- **AliceVision / Meshroom** — Multi-view photometric and geometric consensus scoring, bilateral surfel normal refinement, and dense triangle mesh extraction.
- **Spark 2DGS** — Hardware-accelerated **2D/3D Gaussian Splatting** surfels aligned along surface normals with radial depth sorting and standard binary `.splat` export.

---

## How the Neural-MVS Pipeline Works

Single-frame monocular depth models output **affine-invariant relative disparity** (where scale and depth offset shift on every frame depending on what objects enter or leave the frame). Without multi-view alignment, fusing multiple frames creates layered double walls and unrecognizable haze.

**matrix-depth-field** solves this end-to-end with a seven-stage pipeline:

```text
  Webcam / Mobile Feed (30 Hz)
         │
         ├──► [1. SpatialVisionEngine] Pinhole LK Optical Flow + Mobile Gyroscope
         │           │                 + 48-Slot Temporal FrameSnapshot Ring Buffer
         │           ▼
         └──► [2. Depth Anything V2 Worker (252×196 ViT-14 grid)]
                     │  (Returns raw un-stretched disparity + exact frameId)
                     ▼
              [3. Temporal Sync & Affine Scale-Shift Alignment]
                     │  Solves 1/Z = a·D + b via Huber IRLS against existing 3D map
                     ▼
              [4. MIT JSFeat ORB + ml-matrix SVD Kabsch RANSAC]
                     │  Matches 256-bit ORB descriptors across keyframes for 360° loop closure
                     ▼
              [5. COLMAP / AliceVision Geometric Filtering]
                     │  Computes metric Z, analytical normals, perspective surfel radius,
                     │  & drops silhouette flying pixels (|ΔZ|/Z) + grazing angles
                     ▼
              [6. MUSt3R-Inspired 6-DoF Point-to-Plane ICP & Contour Fit]
                     │  Aligns camera pose [R|t] to SpatialCubeGrid & 3D Contour Memory
                     ▼
              [7. Volumetric Surfel Fusion & Spark Gaussian Splatting]
                        (.SPLAT / .PLY / .OBJ / .JSON)
```

### Core Technical Mechanisms

1. **Temporal Snapshot Pairing (`frameId` correlation)**
   Async neural depth inference takes ~80–300 ms depending on hardware. Instead of projecting stale depth onto newer moved RGB frames, every frame sent to Depth Anything V2 is tagged with an exact `frameId` stored in a rolling snapshot ring buffer (`RGBA`, `luma`, `CameraPose`, `gyroUsed`). When inference finishes, geometry is fused using the **exact pixels and camera pose from the moment that frame was captured**, while live 30 fps preview warps the disparity grid using incremental rotation flow.
2. **Global Affine Disparity Alignment (`1/Z = a·D + b`)**
   Depth Anything V2 outputs disparity $D \propto 1/Z$. Instead of min-max stretching every frame independently, `MultiViewAligner` projects the already-reconstructed 3D map into the camera view, matches color-consistent regions, and solves a **5-iteration Huber-weighted IRLS regression** to lock every new keyframe into Frame 1's exact metric scale.
3. **Flying-Pixel & Grazing-Angle Rejection**
   Monocular depth gradients blur across foreground-to-background boundaries, creating floating "curtain" artifacts. `computeMetricPointmap` checks local relative depth jumps ($|\nabla Z|/Z$) and ray viewing incidence ($\cos\theta$) before fusing any surfel.
4. **Point-to-Plane ICP Registration**
   Using a 3×3×3 spatial hash (`SpatialCubeGrid.findNearestCell`), up to 340 surface correspondences per keyframe solve a damped 6×6 Gauss-Newton system minimizing point-to-plane error $((R P_c + t - Q_w) \cdot N_q)^2$, eliminating double-wall drift and feeding corrected poses back to visual odometry.
5. **Bilateral Surfel Normal Smoothing**
   Periodic bilateral normal refinement across neighboring surfels flattens walls and floors smoothly while preserving sharp 90° room corners.
6. **Perspective 2D Gaussian Surfels**
   Each surfel's splat radius scales cleanly with viewing distance ($r \propto Z / f_x$) and aligns to its smoothed surface normal inside World Labs **Spark (`enable2DGS: true`)**.

---

## Features

- **Five Live 3D Rendering Modes**:
  - **Splats** — Surface-aligned 2D Gaussian Splatting (`SparkRenderer` + `PackedSplats` + `SplatMesh`)
  - **Cubes** — Volumetric persistent `SpatialCubeGrid` instanced voxels
  - **Mesh** — Stitched depth-discontinuity-aware triangle surface mesh
  - **Points** — Anti-aliased circular shader point cloud
  - **Wire** — Wireframe surface topology view
- **Three Shading Shaders**: **True RGB**, **Depth Heatmap**, and **Surface Normals**.
- **360° Room & 360° Object Capture Modes**:
  - 24-sector live HUD ring (`15°` per sector) tracking full angular coverage.
  - **360° Room** locks translational drift for clean stationary room sweeps.
  - **360° Object** isolates foreground subjects on an orbital turntable radius with adjustable depth cutoff.
- **Mobile Browser Optimization**:
  - One-tap **Back Cam / Front Cam** lens switching (`facingMode: 'environment' | 'user'`).
  - **DeviceOrientation Gyroscope Fusion** (`MobileGyroTracker`) with iOS permission prompt handling.
  - Live `🟢` / `🔴` **Tracking Health** readout warning when camera velocity or textureless framing risks motion blur.
- **Interactive 3D Cleanup & Refinement Tools**:
  - **Refine 3D** — Prunes isolated transient noise and runs bilateral surfel-normal smoothing.
  - **3D Brush Eraser** — Interactive adjustable-radius sphere raycasted directly against splats, cubes, or meshes to carve unwanted geometry.
  - **Undo Last Frame** & **Prune Stray Noise**.
- **Built-in Demo Scene (No Camera)**: Synthetic 3D studio rig for instant testing without hardware camera access.
- **Industry-Standard Exports**:
  - **`.SPLAT`** — Standard 32-byte binary Gaussian Splat file compatible with SuperSplat, Spark, and Luma viewers.
  - **`.PLY`** — Colored 3D point cloud.
  - **`.OBJ`** — Vertex-colored polygon mesh.
  - **`.JSON`** — Full `matrix-depth-field` voxel/surfel dataset including surface normals, surfel radii, and saved gyroscope camera trajectory.

---

## Project Structure

```text
├── public/
│   ├── icon-192x192.png           # App icon (192×192 PNG)
│   ├── icon-512x512.png           # App icon (512×512 PNG)
│   └── manifest.webmanifest       # PWA manifest for matrix-depth-field
├── src/
│   ├── workers/
│   │   └── neuralDepth.worker.ts  # Depth Anything V2 (WebGPU fp16 / WASM q8) worker
│   ├── vision/
│   │   ├── multiViewAligner.ts    # Affine scale-shift alignment, ICP & geometric filtering
│   │   ├── orbFeatureMatcher.ts   # MIT jsfeat ORB + ml-matrix SVD Kabsch RANSAC loop closure
│   │   ├── spatialVisionEngine.ts # Optical flow, pinhole kinematics & snapshot ring buffer
│   │   ├── spatialCubeGrid.ts     # Persistent surfel volumetric map & normal smoothing
│   │   ├── spatialExporters.ts    # Binary .SPLAT, .PLY & .OBJ exporters
│   │   ├── mobileGyroTracker.ts   # Mobile DeviceOrientation gyroscope tracker
│   │   └── calibrationFeed.ts     # Synthetic studio Demo Scene feed
│   ├── scene/
│   │   └── SpatialViewport.ts     # Three.js + Spark 2DGS viewport & interactive 3D eraser
│   ├── components/
│   │   ├── AboutModal.tsx         # Architecture overview, icon & open-source credits modal
│   │   ├── ControlDock.tsx        # Collapsible bottom control dock
│   │   ├── PanoramaRingOverlay.tsx# 24-sector 360° room/object capture HUD
│   │   └── ViewfinderOverlay.tsx  # Contours / LK Flow / Depth live camera preview
│   ├── types/
│   │   └── scanner.ts             # Shared TypeScript interfaces
│   └── App.tsx                    # Main orchestration loop & state management
├── index.html
├── package.json
└── vite.config.ts
```

---

## Getting Started

### Prerequisites
- **Node.js 20+**
- A modern browser with **WebGL2** (and **WebGPU** recommended for fastest Depth Anything V2 inference; quantized WASM runs automatically as fallback).

### Installation & Development

```bash
# Install dependencies
npm install

# Start development server on port 3000
npm run dev

# Type-check with TypeScript
npm run lint

# Build production bundle
npm run build
```

> **Note:** Live webcam access (`navigator.mediaDevices.getUserMedia`) and mobile gyroscope permissions require **HTTPS** (or `localhost` during local development). Without a camera, click **Demo Scene** in the bottom dock to explore the reconstruction pipeline immediately.

---

## Credits & Architectural Acknowledgments

**matrix-depth-field** stands on the shoulders of groundbreaking open-source research and computer vision engineering from the following projects and authors:

| Project / Library | Authors / Organization | Contribution to `matrix-depth-field` | Link |
| :--- | :--- | :--- | :--- |
| **Depth Anything V2** | Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao (HKU / TikTok) | Monocular relative disparity foundation model (`onnx-community/depth-anything-v2-small`) powering per-frame dense geometry prediction | [GitHub](https://github.com/DepthAnything/Depth-Anything-V2) |
| **MUSt3R** | NAVER LABS Europe | Multi-view global coordinate unification principles, Point-to-Plane ICP 6-DoF alignment, and keyframe memory design | [GitHub](https://github.com/naver/must3r) |
| **COLMAP** | Johannes L. Schönberger (ETH Zurich) | Incremental SfM pinhole kinematics, outlier filtering, multi-view depth-edge & grazing-angle culling (BSD-3-Clause) | [GitHub](https://github.com/colmap/colmap) |
| **AliceVision / Meshroom** | AliceVision Association | Multi-view geometric consistency scoring, bilateral normal refinement, and surface meshing philosophy (MPL-2.0) | [Website](https://alicevision.org/) |
| **JSFeat (`jsfeat`)** | Eugene Zatepyakin | MIT-licensed FAST corner detector & rotated 256-bit ORB descriptor extraction for frame-to-frame & loop-closure tracking | [GitHub](https://github.com/inspirit/jsfeat) |
| **ml-matrix** | Michaël Zasso (`mljs`) | MIT-licensed Singular Value Decomposition (SVD) powering 3D-3D Kabsch RANSAC rigid pose registration | [GitHub](https://github.com/mljs/matrix) |
| **MediaPipe Tasks Vision** | Google MediaPipe | Apache-2.0 `FaceLandmarker` driving 478-landmark, 854-triangle 3D Face Gen with 52 blendshape expressions | [GitHub](https://github.com/google-ai-edge/mediapipe) |
| **Spark (`@sparkjsdev/spark`)** | World Labs | Real-time WebGL2 **2D/3D Gaussian Splatting** renderer (`SparkRenderer`, `PackedSplats`, `SplatMesh`) with radial depth sorting | [GitHub](https://github.com/sparkjsdev/spark) |
| **Transformers.js (`@huggingface/transformers`)** | Hugging Face | Client-side ONNX Runtime Web execution supporting WebGPU (`fp16`) and WebAssembly (`q8`) directly inside browser Web Workers | [GitHub](https://github.com/huggingface/transformers.js) |
| **Three.js** | Three.js Authors | WebGL2 spatial viewport, OrbitControls, studio lighting/PMREM environment, instanced cubes, and raycasting | [Website](https://threejs.org/) |
| **React, Vite, Tailwind CSS, Lucide** | Open Source Communities | UI framework, ES module worker bundling, styling, and vector iconography | — |

---

## License

Built with clean TypeScript implementations inspired by permissive open-source computer vision architectures (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `MPL-2.0`). All bundled npm packages are permissively licensed (`MIT` / `Apache-2.0` / `BSD-2-Clause` / `ISC`). Refer to each upstream project's repository for its respective license terms.
