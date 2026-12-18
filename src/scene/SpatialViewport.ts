import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  PackedSplats,
  setPackedSplat,
  SparkRenderer,
  SplatMesh,
} from '@sparkjsdev/spark';
import type {
  CameraPose,
  ColorMode,
  DepthFrame,
  FrameSnapshot,
  RenderMode,
  RoomDimensions,
  SavedCameraPose,
  ScanConfig,
} from '../types/scanner';
import { SpatialCubeGrid } from '../vision/spatialCubeGrid';
import {
  createCameraIntrinsics,
  MultiViewAligner,
  poseToMatrix,
  sampleContourMaskBlock,
} from '../vision/multiViewAligner';
import { OrbFeatureMatcher } from '../vision/orbFeatureMatcher';
import {
  exportGaussianSplatBinary,
  exportMeshToOBJ,
  exportPointCloudToPLY,
} from '../vision/spatialExporters';
import {
  buildUnifiedReducedMesh,
  type UnifiedReducedMesh,
} from '../vision/intelligentMeshBuilder';
import type { FaceMeshResult } from '../vision/faceMeshGenerator';

export type CameraPreset =
  | 'isometric'
  | 'front'
  | 'top'
  | 'pov'
  | 'inside360'
  | 'object360'
  | 'face';

const MAX_LIVE_POINTS = 320 * 240;
const MAX_ACCUM_POINTS = 240_000;
const MAX_SPARK_SPLATS = 196_608;
const MAX_CONTOUR_POINTS = 90_000;
const MAX_VOXELS = 72_000;
const MAX_MESH_VERTS = 320 * 240;
const MAX_MESH_INDICES = 319 * 239 * 6;
const MAX_PATH_POINTS = 512;

// Pre-allocated math helpers for zero-GC render and update loops
const _vec3 = new THREE.Vector3();
const _targetVec = new THREE.Vector3();
const _camGoalPos = new THREE.Vector3();
const _camGoalTarget = new THREE.Vector3();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _quat = new THREE.Quaternion();
const _mat4 = new THREE.Matrix4();
const _dummyObj = new THREE.Object3D();
const _tmpColor = new THREE.Color();
const _splatNormal = new THREE.Vector3();
const _splatQuat = new THREE.Quaternion();
const _zAxis = new THREE.Vector3(0, 0, 1);

function depthToHeatmap(t: number, out: THREE.Color): void {
  // Perceptually crisp turbo-like cyan -> emerald -> amber -> coral depth ramp
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.33) {
    const k = clamped / 0.33;
    out.setRGB(0.08 + 0.05 * k, 0.35 + 0.48 * k, 0.72 + 0.23 * k);
  } else if (clamped < 0.66) {
    const k = (clamped - 0.33) / 0.33;
    out.setRGB(0.13 + 0.72 * k, 0.83 - 0.05 * k, 0.95 - 0.62 * k);
  } else {
    const k = (clamped - 0.66) / 0.34;
    out.setRGB(0.85 + 0.13 * k, 0.78 - 0.44 * k, 0.33 - 0.15 * k);
  }
}

export class SpatialViewport {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private clock = new THREE.Clock();
  private isSoftwareGl: boolean;
  private frameId = 0;
  private disposed = false;

  // Rendering modes
  private renderMode: RenderMode = 'splats';
  private colorMode: ColorMode = 'rgb';
  private autoTurntable = false;
  private pointSize = 4.6;

  // SparkJS 3D Gaussian Splatting Engine
  private sparkRenderer: SparkRenderer | null = null;
  private packedSplats: PackedSplats | null = null;
  private splatMesh: SplatMesh | null = null;

  // Live point cloud & surface normals + Neural-MVS & ORB-SLAM scratch buffers
  private aligner = new MultiViewAligner();
  private orbMatcher = new OrbFeatureMatcher();
  private lastAlignmentResidualCm = 0;
  private lastContourFitScore = 0;
  private contourAcceptedCount = 0;
  private contourRejectedCount = 0;
  private livePointsGeo: THREE.BufferGeometry;
  private livePointsMat: THREE.ShaderMaterial;
  private livePoints: THREE.Points;
  private livePositions = new Float32Array(MAX_LIVE_POINTS * 3);
  private liveColors = new Float32Array(MAX_LIVE_POINTS * 3);
  private liveNormals = new Float32Array(MAX_LIVE_POINTS * 3);
  private camPositionsScratch = new Float32Array(MAX_LIVE_POINTS * 3);
  private camNormalsScratch = new Float32Array(MAX_LIVE_POINTS * 3);
  private surfelRadiusScratch = new Float32Array(MAX_LIVE_POINTS);
  private surfelConfScratch = new Float32Array(MAX_LIVE_POINTS);
  private metricZScratch = new Float32Array(MAX_LIVE_POINTS);
  private liveForeground = new Uint8Array(MAX_LIVE_POINTS);
  private liveContours = new Uint8Array(MAX_LIVE_POINTS);
  private liveCount = 0;

  // Unified Approximate 3D Cube Space Entity & Contours
  private cubeGrid = new SpatialCubeGrid(0.03, MAX_ACCUM_POINTS);
  private accumGeo: THREE.BufferGeometry;
  private accumPoints: THREE.Points;
  private accumPositions = new Float32Array(MAX_ACCUM_POINTS * 3);
  private accumColors = new Float32Array(MAX_ACCUM_POINTS * 3);
  private accumCount = 0;

  private contourGeo: THREE.BufferGeometry;
  private contourMat: THREE.PointsMaterial;
  private contourPoints: THREE.Points;
  private contourPositions = new Float32Array(MAX_CONTOUR_POINTS * 3);
  private contourCount = 0;
  private roomDimensions: RoomDimensions | null = null;
  private roomBoundsBox = new THREE.Box3();
  private roomBoundsHelper: THREE.Box3Helper;
  private showRoomBounds = true;

  // Saved camera trajectory (from gyroscope / visual odometry)
  private savedCameraPath: SavedCameraPose[] = [];
  private cameraPathGeo: THREE.BufferGeometry;
  private cameraPathPositions = new Float32Array(MAX_PATH_POINTS * 3);
  private cameraPathLine: THREE.Line;
  private showCameraPath = true;

  // Interactive 3D Calibration Eraser
  private eraserActive = false;
  private eraserRadius = 0.38;
  private eraserDragging = false;
  private eraserCursorMesh: THREE.Mesh;
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();
  private dragPlane = new THREE.Plane();
  private rayHitVec = new THREE.Vector3();

  // Sculpted live/face mesh + unified reduced multi-view mesh + wireframe
  private meshGeo: THREE.BufferGeometry;
  private meshMat: THREE.MeshStandardMaterial;
  private wireframeMat: THREE.MeshBasicMaterial;
  private surfaceMesh: THREE.Mesh;
  private wireMesh: THREE.Mesh;
  private unifiedMeshGeo: THREE.BufferGeometry;
  private unifiedMesh: THREE.Mesh;
  private unifiedWireMesh: THREE.Mesh;
  private unifiedMeshData: UnifiedReducedMesh | null = null;
  private accumMeshGroup = new THREE.Group();
  private meshPositions = new Float32Array(MAX_MESH_VERTS * 3);
  private meshColors = new Float32Array(MAX_MESH_VERTS * 3);
  private meshIndices = new Uint32Array(MAX_MESH_INDICES);
  private meshVertCount = 0;
  private meshIndexCount = 0;
  private lastGridCols = 0;
  private lastGridRows = 0;
  private lastDepthScale = 1.15;
  private lastVoxelSize = 0.055;
  private droppedFastCount = 0;

  // Face Gen 3D mode state
  private faceGenActive = false;
  private faceVertexCount = 0;
  private faceIndexCount = 0;
  private faceNormals: Float32Array | null = null;

  // Volumetric voxel grid
  private voxelMesh: THREE.InstancedMesh;
  private voxelMap = new Map<string, number>();
  private voxelCount = 0;

  // Live webcam frustum + keyframe trail
  private liveCameraRig: THREE.Group;
  private keyframeGroup: THREE.Group;
  private frustumGeo: THREE.BufferGeometry;
  private frustumMat: THREE.LineBasicMaterial;
  private keyframeCount = 0;
  private objectPivotGroup = new THREE.Group();

  // Smooth camera transition state
  private transitionActive = false;
  private onContextLostCb?: (lost: boolean) => void;
  private onSpaceUpdatedCb?: (info: {
    cubeCellCount: number;
    contourCellCount: number;
    keyframeCount: number;
    contourFitScore: number;
    contourAcceptedCount: number;
    contourRejectedCount: number;
    droppedFastCount: number;
    anchoredEdgeCount: number;
    meshTriangleCount: number;
    meshReductionPct: number;
    roomDimensions: RoomDimensions | null;
  }) => void;

  constructor(
    container: HTMLElement,
    onContextLost?: (lost: boolean) => void,
    onSpaceUpdated?: (info: {
      cubeCellCount: number;
      contourCellCount: number;
      keyframeCount: number;
      contourFitScore: number;
      contourAcceptedCount: number;
      contourRejectedCount: number;
      droppedFastCount: number;
      anchoredEdgeCount: number;
      meshTriangleCount: number;
      meshReductionPct: number;
      roomDimensions: RoomDimensions | null;
    }) => void
  ) {
    this.container = container;
    this.onContextLostCb = onContextLost;
    this.onSpaceUpdatedCb = onSpaceUpdated;

    // Software WebGL probe
    this.isSoftwareGl = (() => {
      const gl = document.createElement('canvas').getContext('webgl2');
      if (!gl) return true;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
      const gpu = String(gl.getParameter(param));
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    this.renderer = new THREE.WebGLRenderer({
      antialias: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';

    container.appendChild(this.renderer.domElement);

    this.renderer.domElement.addEventListener('webglcontextlost', this.handleContextLost);
    this.renderer.domElement.addEventListener('webglcontextrestored', this.handleContextRestored);

    this.scene = new THREE.Scene();
    const bgHex = 0x080a0f;
    this.scene.background = new THREE.Color(bgHex);
    this.scene.fog = new THREE.FogExp2(bgHex, 0.016);

    // Mandatory studio environment reflection
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(54, width / height, 0.04, 160);
    this.camera.position.set(0.45, 0.55, 1.35);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 0.4;
    this.controls.maxDistance = 34;
    this.controls.maxPolarAngle = Math.PI * 0.85;
    this.controls.target.set(0, 0.05, -2.0);
    this.controls.update();

    this.controls.addEventListener('start', () => {
      this.transitionActive = false;
    });

    // Initialize SparkJS 2D Gaussian Splatting (oriented flat tangent disks)
    try {
      this.sparkRenderer = new SparkRenderer({
        renderer: this.renderer,
        enable2DGS: true,
        blurAmount: 0.14,
        falloff: 0.78,
        focalAdjustment: 1.0,
        sortRadial: true,
        minSortIntervalMs: 32,
      });
      this.scene.add(this.sparkRenderer);

      this.packedSplats = new PackedSplats({ maxSplats: MAX_SPARK_SPLATS });
      this.packedSplats.ensureSplats(MAX_SPARK_SPLATS);
      this.packedSplats.numSplats = 0;

      this.splatMesh = new SplatMesh({
        packedSplats: this.packedSplats,
        raycastable: true,
      });
      this.splatMesh.frustumCulled = false;
      this.splatMesh.visible = this.renderMode === 'splats';
      this.scene.add(this.splatMesh);
    } catch {
      this.sparkRenderer = null;
      this.packedSplats = null;
      this.splatMesh = null;
    }

    this.setupStudioLighting();
    this.setupSpatialFloor();

    // Initialize Live Point Cloud with anti-aliased circular shader splats
    this.livePointsGeo = new THREE.BufferGeometry();
    this.livePointsGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(this.livePositions, 3)
    );
    this.livePointsGeo.setAttribute(
      'color',
      new THREE.BufferAttribute(this.liveColors, 3)
    );
    this.livePointsGeo.setDrawRange(0, 0);

    this.livePointsMat = new THREE.ShaderMaterial({
      uniforms: {
        uPointSize: { value: this.pointSize * (this.isSoftwareGl ? 1.0 : Math.min(window.devicePixelRatio, 2)) },
      },
      vertexShader: `
        attribute vec3 color;
        varying vec3 vColor;
        uniform float uPointSize;
        void main() {
          vColor = color;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = clamp(uPointSize * (6.2 / max(0.35, -mvPosition.z)), 2.2, 22.0);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        void main() {
          vec2 uv = gl_PointCoord - vec2(0.5);
          float r2 = dot(uv, uv);
          if (r2 > 0.25) discard;
          float alpha = smoothstep(0.25, 0.08, r2);
          gl_FragColor = vec4(vColor, alpha);
        }
      `,
      transparent: true,
      depthWrite: true,
    });

    this.livePoints = new THREE.Points(this.livePointsGeo, this.livePointsMat);
    this.livePoints.frustumCulled = false;
    this.scene.add(this.livePoints);

    // Accumulated Point Cloud
    this.accumGeo = new THREE.BufferGeometry();
    this.accumGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(this.accumPositions, 3)
    );
    this.accumGeo.setAttribute(
      'color',
      new THREE.BufferAttribute(this.accumColors, 3)
    );
    this.accumGeo.setDrawRange(0, 0);
    this.accumPoints = new THREE.Points(this.accumGeo, this.livePointsMat);
    this.accumPoints.frustumCulled = false;
    this.scene.add(this.accumPoints);

    // Sculpted Surface Mesh & Wireframe
    this.meshGeo = new THREE.BufferGeometry();
    this.meshGeo.setAttribute('position', new THREE.BufferAttribute(this.meshPositions, 3));
    this.meshGeo.setAttribute('color', new THREE.BufferAttribute(this.meshColors, 3));
    this.meshGeo.setIndex(new THREE.BufferAttribute(this.meshIndices, 1));
    this.meshGeo.setDrawRange(0, 0);

    this.meshMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.62,
      metalness: 0.08,
      side: THREE.DoubleSide,
    });

    this.wireframeMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      wireframe: true,
      transparent: true,
      opacity: 0.72,
    });

    this.surfaceMesh = new THREE.Mesh(this.meshGeo, this.meshMat);
    this.surfaceMesh.frustumCulled = false;
    this.surfaceMesh.visible = false;
    this.scene.add(this.surfaceMesh);

    this.wireMesh = new THREE.Mesh(this.meshGeo, this.wireframeMat);
    this.wireMesh.frustumCulled = false;
    this.wireMesh.visible = false;
    this.scene.add(this.wireMesh);

    // Unified connected & intelligently deduplicated multi-view room/object mesh
    this.unifiedMeshGeo = new THREE.BufferGeometry();
    this.unifiedMesh = new THREE.Mesh(this.unifiedMeshGeo, this.meshMat);
    this.unifiedMesh.frustumCulled = false;
    this.unifiedMesh.visible = false;
    this.scene.add(this.unifiedMesh);

    this.unifiedWireMesh = new THREE.Mesh(this.unifiedMeshGeo, this.wireframeMat);
    this.unifiedWireMesh.frustumCulled = false;
    this.unifiedWireMesh.visible = false;
    this.scene.add(this.unifiedWireMesh);

    this.accumMeshGroup.visible = false;
    this.scene.add(this.accumMeshGroup);

    // Volumetric Voxel InstancedMesh
    const voxelBox = new THREE.BoxGeometry(1, 1, 1);
    const voxelMat = new THREE.MeshStandardMaterial({
      roughness: 0.58,
      metalness: 0.06,
    });
    this.voxelMesh = new THREE.InstancedMesh(voxelBox, voxelMat, MAX_VOXELS);
    this.voxelMesh.count = 0;
    this.voxelMesh.frustumCulled = false;
    this.voxelMesh.visible = false;
    this.voxelMesh.instanceColor = new THREE.InstancedBufferAttribute(
      new Float32Array(MAX_VOXELS * 3),
      3
    );
    this.scene.add(this.voxelMesh);

    // Camera Frustum Rig
    this.frustumGeo = this.createFrustumGeometry(0.32, 0.24, 0.42);
    this.frustumMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.9,
    });
    this.liveCameraRig = this.buildCameraRigGroup();
    this.scene.add(this.liveCameraRig);

    this.keyframeGroup = new THREE.Group();
    this.scene.add(this.keyframeGroup);

    // Structural Room Contour Points Overlay
    this.contourGeo = new THREE.BufferGeometry();
    this.contourGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(this.contourPositions, 3)
    );
    this.contourGeo.setDrawRange(0, 0);
    this.contourMat = new THREE.PointsMaterial({
      color: 0x22d3ee,
      size: 0.045,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.85,
    });
    this.contourPoints = new THREE.Points(this.contourGeo, this.contourMat);
    this.contourPoints.frustumCulled = false;
    this.scene.add(this.contourPoints);

    // Approximate Room Bounding Cube Envelope
    this.roomBoundsHelper = new THREE.Box3Helper(this.roomBoundsBox, 0x38bdf8);
    this.roomBoundsHelper.visible = false;
    (this.roomBoundsHelper.material as THREE.LineBasicMaterial).transparent = true;
    (this.roomBoundsHelper.material as THREE.LineBasicMaterial).opacity = 0.45;
    this.scene.add(this.roomBoundsHelper);

    // Saved Gyroscope Camera Trajectory Path
    this.cameraPathGeo = new THREE.BufferGeometry();
    this.cameraPathGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(this.cameraPathPositions, 3)
    );
    this.cameraPathGeo.setDrawRange(0, 0);
    this.cameraPathLine = new THREE.Line(
      this.cameraPathGeo,
      new THREE.LineBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.85,
      })
    );
    this.cameraPathLine.frustumCulled = false;
    this.scene.add(this.cameraPathLine);

    // Interactive 3D Calibration Eraser Cursor Sphere
    this.eraserCursorMesh = new THREE.Mesh(
      new THREE.SphereGeometry(1, 20, 14),
      new THREE.MeshBasicMaterial({
        color: 0xf43f5e,
        wireframe: true,
        transparent: true,
        opacity: 0.65,
      })
    );
    this.eraserCursorMesh.visible = false;
    this.eraserCursorMesh.scale.setScalar(this.eraserRadius);
    this.scene.add(this.eraserCursorMesh);

    this.raycaster.params.Points.threshold = 0.25;
    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', this.handlePointerDown);
    dom.addEventListener('pointermove', this.handlePointerMove);
    window.addEventListener('pointerup', this.handlePointerUp);

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    window.addEventListener('resize', this.handleResize);
    this.tick();
  }

  private setupStudioLighting(): void {
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 0.75);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff4e6, 1.45);
    keyLight.position.set(4.5, 7, 5);
    keyLight.castShadow = !this.isSoftwareGl;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
    rimLight.position.set(-5, 3, -5);
    this.scene.add(rimLight);
  }

  private setupSpatialFloor(): void {
    const grid = new THREE.GridHelper(24, 24, 0x1e293b, 0x111827);
    grid.position.y = -1.6;
    const mat = grid.material as THREE.Material;
    mat.transparent = true;
    mat.opacity = 0.75;
    this.scene.add(grid);

    // Metric concentric range rings on floor
    const ringMat = new THREE.LineBasicMaterial({
      color: 0x0ea5e9,
      transparent: true,
      opacity: 0.18,
    });
    for (const radius of [1.5, 3.0, 5.0]) {
      const pts: THREE.Vector3[] = [];
      const segs = 64;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * radius, -1.59, Math.sin(a) * radius));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      this.scene.add(new THREE.Line(geo, ringMat));
    }

    // Object 360° turntable target marker at (0, -1.58, -1.9)
    this.objectPivotGroup.position.set(0, -1.58, -1.9);
    const objRingPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 64; i++) {
      const a = (i / 64) * Math.PI * 2;
      objRingPts.push(new THREE.Vector3(Math.cos(a) * 0.9, 0, Math.sin(a) * 0.9));
    }
    const objRingMat = new THREE.LineBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.65,
    });
    this.objectPivotGroup.add(
      new THREE.Line(new THREE.BufferGeometry().setFromPoints(objRingPts), objRingMat)
    );
    const crossGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-0.22, 0, 0),
      new THREE.Vector3(0.22, 0, 0),
      new THREE.Vector3(0, 0, -0.22),
      new THREE.Vector3(0, 0, 0.22),
    ]);
    this.objectPivotGroup.add(new THREE.LineSegments(crossGeo, objRingMat));
    this.objectPivotGroup.visible = false;
    this.scene.add(this.objectPivotGroup);
  }

  private createFrustumGeometry(w: number, h: number, d: number): THREE.BufferGeometry {
    const pts = [
      // 4 pyramid rays from origin to corners
      0, 0, 0, -w, h, -d,
      0, 0, 0, w, h, -d,
      0, 0, 0, w, -h, -d,
      0, 0, 0, -w, -h, -d,
      // Frame rectangle
      -w, h, -d, w, h, -d,
      w, h, -d, w, -h, -d,
      w, -h, -d, -w, -h, -d,
      -w, -h, -d, -w, h, -d,
    ];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    return geo;
  }

  private buildCameraRigGroup(): THREE.Group {
    const group = new THREE.Group();
    const lines = new THREE.LineSegments(this.frustumGeo, this.frustumMat);
    group.add(lines);

    // 3-part optical sensor assembly at camera origin
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(0.16, 0.1, 0.12),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.35, metalness: 0.75 })
    );
    const lensBarrel = new THREE.Mesh(
      new THREE.CylinderGeometry(0.038, 0.042, 0.06, 20),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.25, metalness: 0.9 })
    );
    lensBarrel.rotation.x = Math.PI / 2;
    lensBarrel.position.z = -0.07;

    const glassRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.032, 0.006, 10, 24),
      new THREE.MeshStandardMaterial({
        color: 0x22d3ee,
        emissive: 0x0891b2,
        emissiveIntensity: 0.9,
        roughness: 0.2,
      })
    );
    glassRing.position.z = -0.1;

    group.add(body, lensBarrel, glassRing);
    return group;
  }

  setRenderMode(mode: RenderMode): void {
    this.renderMode = mode;
    if (this.splatMesh) {
      this.splatMesh.visible = mode === 'splats';
    }
    if (this.faceGenActive) {
      this.livePoints.visible = mode === 'points';
      this.accumPoints.visible = false;
      this.surfaceMesh.visible = mode === 'mesh';
      this.wireMesh.visible = mode === 'wireframe';
      this.unifiedMesh.visible = false;
      this.unifiedWireMesh.visible = false;
      this.accumMeshGroup.visible = false;
      this.voxelMesh.visible = mode === 'voxels';
      if (mode === 'splats') {
        this.rebuildSplats();
      } else if (mode === 'voxels') {
        this.rebuildVoxels(this.lastVoxelSize);
      }
      return;
    }

    const hasUnified =
      this.cubeGrid.getCellCount() > 0 &&
      (this.unifiedMeshData?.triangleCount ?? 0) > 0;
    this.livePoints.visible = mode === 'points' && this.accumCount === 0;
    this.accumPoints.visible = mode === 'points' && this.accumCount > 0;
    this.accumMeshGroup.visible = false;

    if ((mode === 'mesh' || mode === 'wireframe') && this.cubeGrid.getCellCount() > 0) {
      this.rebuildUnifiedMesh();
    }
    const unifiedReady = (this.unifiedMeshData?.triangleCount ?? 0) > 0;

    this.unifiedMesh.visible = mode === 'mesh' && unifiedReady;
    this.unifiedWireMesh.visible = mode === 'wireframe' && unifiedReady;
    this.surfaceMesh.visible = mode === 'mesh' && !unifiedReady;
    this.wireMesh.visible = mode === 'wireframe' && !unifiedReady;
    this.voxelMesh.visible = mode === 'voxels';

    if (mode === 'splats') {
      this.rebuildSplats();
    } else if ((mode === 'mesh' || mode === 'wireframe') && !unifiedReady && this.meshVertCount > 0) {
      this.rebuildMeshIndices();
    } else if (mode === 'voxels' && (hasUnified || this.cubeGrid.getCellCount() > 0 || this.liveCount > 0)) {
      this.rebuildVoxels(this.lastVoxelSize);
    }
  }

  setColorMode(mode: ColorMode): void {
    this.colorMode = mode;
  }

  setPointSize(size: number): void {
    this.pointSize = size;
    const dpr = this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2);
    this.livePointsMat.uniforms.uPointSize.value = size * dpr;
  }

  setAutoTurntable(enabled: boolean): void {
    this.autoTurntable = enabled && !this.isSoftwareGl;
    this.controls.autoRotate = this.autoTurntable;
    this.controls.autoRotateSpeed = 1.4;
  }

  setFaceGenMode(enabled: boolean): void {
    this.faceGenActive = enabled;
    if (enabled) {
      this.liveCameraRig.visible = false;
      this.keyframeGroup.visible = false;
      this.roomBoundsHelper.visible = false;
      this.contourPoints.visible = false;
      this.cameraPathLine.visible = false;
      this.accumPoints.visible = false;
      this.unifiedMesh.visible = false;
      this.unifiedWireMesh.visible = false;
      this.accumMeshGroup.visible = false;
      this.setCameraPreset('face');
    } else {
      this.faceVertexCount = 0;
      this.faceIndexCount = 0;
      this.faceNormals = null;
      this.liveCameraRig.visible = true;
      this.keyframeGroup.visible = true;
      this.syncFromCubeGrid();
    }
    this.setRenderMode(this.renderMode);
  }

  updateFromFaceGen(face: FaceMeshResult): void {
    this.faceGenActive = true;
    this.liveCameraRig.visible = false;
    this.keyframeGroup.visible = false;
    this.roomBoundsHelper.visible = false;
    this.contourPoints.visible = false;
    this.cameraPathLine.visible = false;
    this.accumPoints.visible = false;
    this.unifiedMesh.visible = false;
    this.unifiedWireMesh.visible = false;
    this.accumMeshGroup.visible = false;

    if (!face.detected || face.vertexCount === 0) {
      return;
    }

    const vCount = Math.min(MAX_MESH_VERTS, face.vertexCount);
    const iCount = Math.min(MAX_MESH_INDICES, face.indices.length);

    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < vCount; i++) {
      const z = face.positions[i * 3 + 2];
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    const zSpan = Math.max(0.04, maxZ - minZ);

    for (let i = 0; i < vCount; i++) {
      const i3 = i * 3;
      const x = face.positions[i3];
      const y = face.positions[i3 + 1];
      const z = face.positions[i3 + 2];

      this.meshPositions[i3] = x;
      this.meshPositions[i3 + 1] = y;
      this.meshPositions[i3 + 2] = z;
      this.livePositions[i3] = x;
      this.livePositions[i3 + 1] = y;
      this.livePositions[i3 + 2] = z;

      const nx = face.normals[i3];
      const ny = face.normals[i3 + 1];
      const nz = face.normals[i3 + 2];
      this.liveNormals[i3] = nx;
      this.liveNormals[i3 + 1] = ny;
      this.liveNormals[i3 + 2] = nz;

      let r = face.colors[i3];
      let g = face.colors[i3 + 1];
      let b = face.colors[i3 + 2];
      if (this.colorMode === 'depth') {
        const dNorm = (z - minZ) / zSpan;
        depthToHeatmap(dNorm, _tmpColor);
        r = _tmpColor.r;
        g = _tmpColor.g;
        b = _tmpColor.b;
      } else if (this.colorMode === 'normals') {
        r = 0.5 + nx * 0.5;
        g = 0.5 + ny * 0.5;
        b = 0.5 + nz * 0.5;
      }

      this.meshColors[i3] = r;
      this.meshColors[i3 + 1] = g;
      this.meshColors[i3 + 2] = b;
      this.liveColors[i3] = r;
      this.liveColors[i3 + 1] = g;
      this.liveColors[i3 + 2] = b;
      this.liveForeground[i] = 1;
      this.surfelRadiusScratch[i] = 0.0085;
    }

    this.meshIndices.set(face.indices.subarray(0, iCount));
    this.meshVertCount = vCount;
    this.meshIndexCount = iCount;
    this.faceVertexCount = vCount;
    this.faceIndexCount = iCount;
    this.faceNormals = face.normals;
    this.liveCount = vCount;

    (this.meshGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.meshGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    this.meshGeo.getIndex()!.needsUpdate = true;
    this.meshGeo.setDrawRange(0, iCount);
    this.meshGeo.computeVertexNormals();

    (this.livePointsGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.livePointsGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    this.livePointsGeo.setDrawRange(0, vCount);

    this.surfaceMesh.visible = this.renderMode === 'mesh';
    this.wireMesh.visible = this.renderMode === 'wireframe';
    this.livePoints.visible = this.renderMode === 'points';
    if (this.splatMesh) {
      this.splatMesh.visible = this.renderMode === 'splats';
    }
    this.voxelMesh.visible = this.renderMode === 'voxels';

    if (this.renderMode === 'splats') {
      this.rebuildFaceSplats(vCount);
    } else if (this.renderMode === 'voxels') {
      this.rebuildVoxels(0.014);
    }
  }

  private rebuildFaceSplats(vCount: number): void {
    if (!this.packedSplats || !this.splatMesh) return;
    const packedArr = this.packedSplats.ensureSplats(MAX_SPARK_SPLATS);
    const count = Math.min(vCount, MAX_SPARK_SPLATS);
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      _splatNormal
        .set(this.liveNormals[i3], this.liveNormals[i3 + 1], this.liveNormals[i3 + 2])
        .normalize();
      _splatQuat.setFromUnitVectors(_zAxis, _splatNormal);
      const sRadius = 0.011;
      setPackedSplat(
        packedArr,
        i,
        this.livePositions[i3],
        this.livePositions[i3 + 1],
        this.livePositions[i3 + 2],
        sRadius,
        sRadius,
        0,
        _splatQuat.x,
        _splatQuat.y,
        _splatQuat.z,
        _splatQuat.w,
        0.95,
        this.liveColors[i3],
        this.liveColors[i3 + 1],
        this.liveColors[i3 + 2]
      );
    }
    this.packedSplats.numSplats = count;
    this.packedSplats.needsUpdate = true;
    this.splatMesh.numSplats = count;
    this.splatMesh.updateGenerator();
    this.sparkRenderer?.setDirty();
  }

  setCameraPreset(preset: CameraPreset, currentPose?: CameraPose): void {
    this.transitionActive = true;
    switch (preset) {
      case 'isometric':
        _camGoalPos.set(3.2, 2.2, 3.6);
        _camGoalTarget.set(0, 0.1, -1.8);
        break;
      case 'front':
        _camGoalPos.set(0, 0.25, 2.8);
        _camGoalTarget.set(0, 0, -2.0);
        break;
      case 'top':
        _camGoalPos.set(0, 6.2, -1.6);
        _camGoalTarget.set(0, 0, -2.0);
        break;
      case 'pov':
        if (currentPose) {
          _camGoalPos.set(currentPose.x, currentPose.y + 0.15, currentPose.z + 0.45);
          _euler.set(currentPose.pitch, currentPose.yaw, 0, 'YXZ');
          _vec3.set(0, 0, -2.2).applyEuler(_euler);
          _camGoalTarget.set(
            currentPose.x + _vec3.x,
            currentPose.y + _vec3.y,
            currentPose.z + _vec3.z
          );
        } else {
          _camGoalPos.set(0, 0.15, 0.5);
          _camGoalTarget.set(0, 0, -2.0);
        }
        break;
      case 'inside360':
        _camGoalPos.set(0, 0.08, 0.08);
        _camGoalTarget.set(0, 0.05, -0.5);
        break;
      case 'object360':
        _camGoalPos.set(2.3, 1.35, 0.2);
        _camGoalTarget.set(0, 0, -1.9);
        break;
      case 'face':
        _camGoalPos.set(0.14, 0.08, 0.16);
        _camGoalTarget.set(0, 0.05, -0.55);
        break;
    }
  }

  clearAccumulatedSpace(): void {
    this.aligner.reset();
    this.orbMatcher.clear();
    this.lastAlignmentResidualCm = 0;
    this.lastContourFitScore = 0;
    this.contourAcceptedCount = 0;
    this.contourRejectedCount = 0;
    this.droppedFastCount = 0;
    this.unifiedMeshData = null;
    this.faceVertexCount = 0;
    this.faceIndexCount = 0;
    this.faceNormals = null;
    this.cubeGrid.clear();
    this.accumCount = 0;
    this.accumGeo.setDrawRange(0, 0);
    this.contourCount = 0;
    this.contourGeo.setDrawRange(0, 0);
    this.roomDimensions = null;
    this.roomBoundsHelper.visible = false;
    this.savedCameraPath = [];
    this.cameraPathGeo.setDrawRange(0, 0);

    this.voxelMap.clear();
    this.voxelCount = 0;
    this.voxelMesh.count = 0;

    if (this.packedSplats && this.splatMesh) {
      this.packedSplats.numSplats = 0;
      this.packedSplats.needsUpdate = true;
      this.splatMesh.numSplats = 0;
      this.splatMesh.updateGenerator();
      this.sparkRenderer?.setDirty();
    }

    while (this.keyframeGroup.children.length > 0) {
      const child = this.keyframeGroup.children[0] as THREE.LineSegments;
      child.material && (child.material as THREE.Material).dispose();
      this.keyframeGroup.remove(child);
    }
    while (this.accumMeshGroup.children.length > 0) {
      const m = this.accumMeshGroup.children[0] as THREE.Mesh;
      m.geometry.dispose();
      this.accumMeshGroup.remove(m);
    }
    this.unifiedMeshGeo.setIndex([]);
    this.unifiedMeshGeo.deleteAttribute('position');
    this.unifiedMeshGeo.deleteAttribute('color');
    this.unifiedMeshGeo.deleteAttribute('normal');
    this.unifiedMesh.visible = false;
    this.unifiedWireMesh.visible = false;
    this.surfaceMesh.visible = this.renderMode === 'mesh';
    this.wireMesh.visible = this.renderMode === 'wireframe';
    this.keyframeCount = 0;
  }

  getCubeCellCount(): number {
    return this.cubeGrid.getCellCount();
  }

  flushLatestFrameFallback(frame: DepthFrame, config: ScanConfig, gyroUsed: boolean): boolean {
    if (this.faceGenActive || this.cubeGrid.getCellCount() > 0 || this.liveCount === 0) return false;
    this.appendKeyframeToSpace(frame, config, this.liveCount, gyroUsed);
    return this.cubeGrid.getCellCount() > 0;
  }

  setEraserConfig(active: boolean, radius: number): void {
    this.eraserActive = active;
    this.eraserRadius = radius;
    this.eraserCursorMesh.scale.setScalar(radius);
    this.eraserCursorMesh.visible = active;
    this.controls.enabled = !active;
    this.renderer.domElement.style.cursor = active ? 'crosshair' : 'grab';
    if (!active) {
      this.eraserDragging = false;
    }
  }

  setRoomOverlayVisibility(showBounds: boolean, showPath: boolean): void {
    this.showRoomBounds = showBounds;
    this.showCameraPath = showPath;
    if (this.faceGenActive) {
      this.roomBoundsHelper.visible = false;
      this.cameraPathLine.visible = false;
      this.contourPoints.visible = false;
      return;
    }
    this.roomBoundsHelper.visible = showBounds && this.roomDimensions !== null;
    this.cameraPathLine.visible = showPath && this.savedCameraPath.length > 1;
    this.contourPoints.visible = showBounds && this.contourCount > 0;
  }

  pruneStrayNoise(): number {
    const removed = this.cubeGrid.pruneStrayNoise();
    if (removed > 0) {
      this.syncFromCubeGrid();
      this.rebuildUnifiedMesh();
    }
    return removed;
  }

  runGlobalRefinement(): number {
    const removed = this.cubeGrid.pruneStrayNoise();
    this.cubeGrid.refineSurfelsAndNormals();
    this.syncFromCubeGrid();
    this.rebuildUnifiedMesh();
    return removed;
  }

  rebuildUnifiedMesh(): UnifiedReducedMesh | null {
    if (this.cubeGrid.getCellCount() < 3) {
      this.unifiedMeshData = null;
      this.unifiedMesh.visible = false;
      this.unifiedWireMesh.visible = false;
      return null;
    }
    const unified = buildUnifiedReducedMesh(this.cubeGrid);
    this.unifiedMeshData = unified;
    if (unified.vertexCount > 0 && unified.triangleCount > 0) {
      this.unifiedMeshGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(unified.positions, 3)
      );
      this.unifiedMeshGeo.setAttribute(
        'color',
        new THREE.BufferAttribute(unified.colors, 3)
      );
      this.unifiedMeshGeo.setAttribute(
        'normal',
        new THREE.BufferAttribute(unified.normals, 3)
      );
      this.unifiedMeshGeo.setIndex(new THREE.BufferAttribute(unified.indices, 1));
      this.unifiedMeshGeo.setDrawRange(0, unified.indices.length);
      this.unifiedMeshGeo.computeBoundingSphere();

      if (!this.faceGenActive) {
        this.unifiedMesh.visible = this.renderMode === 'mesh';
        this.unifiedWireMesh.visible = this.renderMode === 'wireframe';
        this.surfaceMesh.visible = false;
        this.wireMesh.visible = false;
      }
    }
    this.emitSpaceUpdated();
    return unified;
  }

  undoLastKeyframe(): number {
    const last = this.savedCameraPath.pop();
    if (!last) return 0;
    const removed = this.cubeGrid.removeByKeyframeId(last.id);
    const lastMarker = this.keyframeGroup.children[this.keyframeGroup.children.length - 1] as
      | THREE.LineSegments
      | undefined;
    if (lastMarker) {
      (lastMarker.material as THREE.Material).dispose();
      this.keyframeGroup.remove(lastMarker);
    }
    const lastPatch = this.accumMeshGroup.children[this.accumMeshGroup.children.length - 1] as
      | THREE.Mesh
      | undefined;
    if (lastPatch) {
      lastPatch.geometry.dispose();
      this.accumMeshGroup.remove(lastPatch);
    }
    this.keyframeCount = Math.max(0, this.keyframeCount - 1);
    this.updateCameraPathLine();
    this.syncFromCubeGrid();
    return removed;
  }

  getSavedCameraPath(): SavedCameraPose[] {
    return [...this.savedCameraPath];
  }

  exportCubeSpaceJSON(): Blob {
    return this.cubeGrid.exportJSON(this.savedCameraPath);
  }

  updateFromDepthFrame(
    frame: DepthFrame,
    config: ScanConfig,
    captureKeyframe: boolean,
    gyroUsed = false
  ): {
    livePoints: number;
    accumulatedPoints: number;
    voxelCount: number;
    keyframeCount: number;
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
  } {
    const { width: w, height: h, depth, disparity, rgba, pose, contourMask } = frame;
    const step = Math.max(1, Math.round(config.densityStep));
    const intrinsics = createCameraIntrinsics(w, h, 54);

    this.cubeGrid.setCubeSize(config.cubeSize);
    this.contourMat.size = config.edgesOnlyMode ? 0.062 : 0.045;

    let affine = this.aligner.getAffineParams();
    if (!affine.calibrated || this.cubeGrid.getCellCount() < 120) {
      this.aligner.calibrateInitialScale(disparity, config.depthScale);
      affine = this.aligner.getAffineParams();
    }

    const ptRes = this.aligner.computeMetricPointmap(
      disparity,
      rgba,
      intrinsics,
      step,
      affine.scale,
      affine.shift,
      this.camPositionsScratch,
      this.camNormalsScratch,
      this.surfelRadiusScratch,
      this.surfelConfScratch,
      this.metricZScratch
    );

    const gridCols = ptRes.gridCols;
    const gridRows = ptRes.gridRows;
    const pCount = ptRes.pointCount;

    poseToMatrix(pose, _mat4);
    const m = _mat4.elements;
    this.liveCameraRig.position.set(pose.x, pose.y, pose.z);
    _euler.set(pose.pitch, pose.yaw, pose.roll, 'YXZ');
    this.liveCameraRig.quaternion.setFromEuler(_euler);

    this.objectPivotGroup.visible = config.scan360Type === 'object';
    if (config.scan360Type === 'object') {
      this.objectPivotGroup.position.z = -config.objectRadius;
    }

    const isObjectMode = config.scan360Type === 'object';
    let liveDrawCount = 0;

    for (let gy = 0; gy < gridRows; gy++) {
      const py = gy * step;
      const nyCentered = (py / Math.max(1, h - 1)) * 2 - 1;
      const rowOffset = py * w;
      for (let gx = 0; gx < gridCols; gx++) {
        const px = gx * step;
        const nxCentered = (px / Math.max(1, w - 1)) * 2 - 1;
        const idx = rowOffset + px;
        const pIdx = gy * gridCols + gx;
        const vIdx = pIdx * 3;

        const cxp = this.camPositionsScratch[vIdx];
        const cyp = this.camPositionsScratch[vIdx + 1];
        const czp = this.camPositionsScratch[vIdx + 2];

        const wx = m[0] * cxp + m[4] * cyp + m[8] * czp + m[12];
        const wy = m[1] * cxp + m[5] * cyp + m[9] * czp + m[13];
        const wz = m[2] * cxp + m[6] * cyp + m[10] * czp + m[14];

        const ncx = this.camNormalsScratch[vIdx];
        const ncy = this.camNormalsScratch[vIdx + 1];
        const ncz = this.camNormalsScratch[vIdx + 2];
        const nwx = m[0] * ncx + m[4] * ncy + m[8] * ncz;
        const nwy = m[1] * ncx + m[5] * ncy + m[9] * ncz;
        const nwz = m[2] * ncx + m[6] * ncy + m[10] * ncz;

        this.livePositions[vIdx] = wx;
        this.livePositions[vIdx + 1] = wy;
        this.livePositions[vIdx + 2] = wz;
        this.liveNormals[vIdx] = nwx;
        this.liveNormals[vIdx + 1] = nwy;
        this.liveNormals[vIdx + 2] = nwz;

        const edgeType = sampleContourMaskBlock(contourMask, px, py, step, w, h);
        const dNorm = depth[idx];
        const radial2 = nxCentered * nxCentered + nyCentered * nyCentered;
        const baseFg =
          this.surfelConfScratch[pIdx] > 0 &&
          (!isObjectMode || (dNorm >= config.objectDepthCutoff && radial2 <= 0.85));
        const isForeground = baseFg && (!config.edgesOnlyMode || edgeType > 0);
        this.liveForeground[pIdx] = isForeground ? 1 : 0;
        this.liveContours[pIdx] = edgeType > 0 ? 1 : 0;
        if (isForeground) liveDrawCount++;

        if (this.colorMode === 'rgb') {
          const rIdx = idx * 4;
          if (config.edgesOnlyMode && edgeType === 0) {
            this.liveColors[vIdx] = 0.04;
            this.liveColors[vIdx + 1] = 0.06;
            this.liveColors[vIdx + 2] = 0.09;
          } else {
            this.liveColors[vIdx] = rgba[rIdx] / 255;
            this.liveColors[vIdx + 1] = rgba[rIdx + 1] / 255;
            this.liveColors[vIdx + 2] = rgba[rIdx + 2] / 255;
          }
        } else if (this.colorMode === 'depth') {
          depthToHeatmap(dNorm, _tmpColor);
          this.liveColors[vIdx] = _tmpColor.r;
          this.liveColors[vIdx + 1] = _tmpColor.g;
          this.liveColors[vIdx + 2] = _tmpColor.b;
        } else {
          this.liveColors[vIdx] = 0.5 + nwx * 0.5;
          this.liveColors[vIdx + 1] = 0.5 + nwy * 0.5;
          this.liveColors[vIdx + 2] = 0.5 + nwz * 0.5;
        }

        this.meshPositions[vIdx] = wx;
        this.meshPositions[vIdx + 1] = wy;
        this.meshPositions[vIdx + 2] = wz;
        this.meshColors[vIdx] = this.liveColors[vIdx];
        this.meshColors[vIdx + 1] = this.liveColors[vIdx + 1];
        this.meshColors[vIdx + 2] = this.liveColors[vIdx + 2];
      }
    }

    this.liveCount = pCount;
    this.meshVertCount = pCount;
    this.lastGridCols = gridCols;
    this.lastGridRows = gridRows;
    this.lastDepthScale = config.depthScale;
    this.lastVoxelSize = config.cubeSize;

    (this.livePointsGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.livePointsGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    this.livePointsGeo.setDrawRange(0, config.edgesOnlyMode ? 0 : pCount);
    this.livePoints.visible =
      this.renderMode === 'points' && this.accumCount === 0 && !config.edgesOnlyMode;

    if (this.cubeGrid.getCellCount() === 0 && config.edgesOnlyMode) {
      let cIdx = 0;
      for (let i = 0; i < pCount && cIdx < MAX_CONTOUR_POINTS; i++) {
        if (this.liveForeground[i] === 0) continue;
        const i3 = i * 3;
        const o3 = cIdx * 3;
        this.contourPositions[o3] = this.livePositions[i3];
        this.contourPositions[o3 + 1] = this.livePositions[i3 + 1];
        this.contourPositions[o3 + 2] = this.livePositions[i3 + 2];
        cIdx++;
      }
      (this.contourGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      this.contourGeo.setDrawRange(0, cIdx);
      this.contourPoints.visible = cIdx > 0;
    }

    const hasAccumCells = this.cubeGrid.getCellCount() > 0;
    const hasUnifiedMesh = (this.unifiedMeshData?.triangleCount ?? 0) > 0;
    if ((this.renderMode === 'mesh' || this.renderMode === 'wireframe') && !hasUnifiedMesh) {
      this.rebuildMeshIndices();
    }
    this.unifiedMesh.visible = this.renderMode === 'mesh' && hasUnifiedMesh;
    this.unifiedWireMesh.visible = this.renderMode === 'wireframe' && hasUnifiedMesh;
    this.surfaceMesh.visible = this.renderMode === 'mesh' && !hasUnifiedMesh;
    this.wireMesh.visible = this.renderMode === 'wireframe' && !hasUnifiedMesh;
    this.accumMeshGroup.visible = false;

    if (captureKeyframe) {
      this.appendKeyframeToSpace(frame, config, pCount, gyroUsed);
    }

    // Only rebuild live preview splats/voxels before the first keyframe is fused;
    // once cubeGrid has accumulated memory, syncFromCubeGrid() keeps all views merged cleanly.
    if (!hasAccumCells && !captureKeyframe) {
      if (this.renderMode === 'voxels') {
        this.rebuildVoxels(config.cubeSize);
      } else if (this.renderMode === 'splats') {
        this.rebuildSplats();
      }
    }

    return {
      livePoints: config.edgesOnlyMode ? liveDrawCount : this.liveCount,
      accumulatedPoints: this.accumCount,
      voxelCount: this.voxelCount,
      keyframeCount: this.keyframeCount,
      cubeCellCount: this.cubeGrid.getCellCount(),
      contourCellCount: this.contourCount,
      alignmentResidualCm: this.lastAlignmentResidualCm,
      contourFitScore: this.lastContourFitScore,
      contourAcceptedCount: this.contourAcceptedCount,
      contourRejectedCount: this.contourRejectedCount,
      droppedFastCount: this.droppedFastCount,
      anchoredEdgeCount: this.aligner.getAnchoredEdgeCount(),
      meshTriangleCount: this.unifiedMeshData?.triangleCount ?? 0,
      meshReductionPct: this.unifiedMeshData?.reductionPct ?? 0,
      roomDimensions: this.roomDimensions,
    };
  }

  /**
   * Temporal-exact Neural-MVS Keyframe Fusion with Velocity Guard & Contour-Fit Gating:
   * Drops fast/motion-blurred frames before triangulation, pairs sharp frames with their
   * exact RGBA & Pose, aligns contours against Contour Memory, and builds ONE deduplicated mesh.
   */
  fuseSyncedNeuralKeyframe(
    snapshot: FrameSnapshot,
    disparity: Float32Array,
    config: ScanConfig
  ): {
    accepted: boolean;
    droppedFast: boolean;
    fitScore: number;
    alignedPose: CameraPose;
    residualCm: number;
    icpInliers: number;
    keyframeCount: number;
    cubeCellCount: number;
    anchoredEdgeCount: number;
    contourAcceptedCount: number;
    contourRejectedCount: number;
  } {
    const { width: w, height: h, rgba, pose, contourCount, gyroUsed, contourMask } = snapshot;

    // Velocity & Motion-Blur Guard: keep pose tracking running, but drop fast frames before baking geometry
    if (snapshot.motionVelocity > 6.5 || snapshot.angularVelocityDegSec > 48) {
      this.droppedFastCount++;
      this.emitSpaceUpdated();
      return {
        accepted: false,
        droppedFast: true,
        fitScore: this.lastContourFitScore,
        alignedPose: pose,
        residualCm: this.lastAlignmentResidualCm,
        icpInliers: 0,
        keyframeCount: this.keyframeCount,
        cubeCellCount: this.cubeGrid.getCellCount(),
        anchoredEdgeCount: this.aligner.getAnchoredEdgeCount(),
        contourAcceptedCount: this.contourAcceptedCount,
        contourRejectedCount: this.contourRejectedCount,
      };
    }

    const step = Math.max(1, Math.round(config.densityStep));
    const intrinsics = createCameraIntrinsics(w, h, 54);
    this.cubeGrid.setCubeSize(config.cubeSize);
    const kfId = this.keyframeCount + 1;
    const lockTranslation = config.scan360Type !== 'object';

    // 1. Bootstrap disparity -> metric Z using current affine scale, then run ORB visual alignment FIRST
    //    so Z-buffer scale regression projects the existing 3D map onto the rotation-corrected pose!
    let seedAffine = this.aligner.getAffineParams();
    if (!seedAffine.calibrated || this.cubeGrid.getCellCount() < 120) {
      const cal = this.aligner.calibrateInitialScale(disparity, config.depthScale);
      seedAffine = { scale: cal.scale, shift: cal.shift, calibrated: true };
    }
    for (let i = 0; i < w * h; i++) {
      const invZ = Math.max(0.115, seedAffine.scale * disparity[i] + seedAffine.shift);
      this.metricZScratch[i] = Math.max(0.36, Math.min(8.6, 1 / invZ));
    }

    const orbFeatures = this.orbMatcher.extractOrbFeatures(
      rgba,
      w,
      h,
      this.metricZScratch,
      intrinsics
    );
    const orbRes = this.orbMatcher.registerWithORB(pose, orbFeatures, lockTranslation);
    const orbSeedPose = orbRes.matched ? orbRes.alignedPose : pose;

    // 2. Align Depth Anything V2 disparity (a*D + b = 1/Z) using the ORB-aligned camera pose
    const scaleRes = this.aligner.alignDisparityToGrid(
      disparity,
      rgba,
      intrinsics,
      orbSeedPose,
      this.cubeGrid,
      config.depthScale
    );

    // 3. Compute bilaterally-denoised metric pointmap, wide-stencil normals & flying-pixel mask
    const ptRes = this.aligner.computeMetricPointmap(
      disparity,
      rgba,
      intrinsics,
      step,
      scaleRes.scale,
      scaleRes.shift,
      this.camPositionsScratch,
      this.camNormalsScratch,
      this.surfelRadiusScratch,
      this.surfelConfScratch,
      this.metricZScratch
    );

    // Refresh ORB 3D cam coords using denoised/calibrated Z when orbiting an object
    if (!lockTranslation && orbFeatures.length > 0) {
      for (let i = 0; i < orbFeatures.length; i++) {
        const f = orbFeatures[i];
        const Z = this.metricZScratch[f.v * w + f.u];
        if (Number.isFinite(Z) && Z >= 0.36 && Z <= 8.6) {
          f.camX = ((f.u - intrinsics.cx) / intrinsics.fx) * Z;
          f.camY = -((f.v - intrinsics.cy) / intrinsics.fy) * Z;
          f.camZ = -Z;
        }
      }
    }

    // 3.5. Structural Contour-to-Contour Edge Alignment (pre-alignment pass)
    const contourPreFit = this.aligner.evaluateAndRefineContourFit(
      orbSeedPose,
      contourMask,
      this.camPositionsScratch,
      this.surfelConfScratch,
      ptRes.gridCols,
      ptRes.gridRows,
      step,
      w,
      h,
      kfId,
      config.minContourFit,
      config.requireContourFit,
      lockTranslation,
      false,
      orbRes.matched
    );

    // 4. Dense Point-to-Plane ICP 6-DoF refinement when surfaces exist and not edgesOnlyMode
    let alignedPose = contourPreFit.alignedPose;
    let residualCm = orbRes.matched ? orbRes.residualCm : 0;
    let icpInliers = orbRes.matched ? orbRes.inliers : 0;

    if (!config.edgesOnlyMode && this.cubeGrid.getCellCount() >= 180) {
      const alignRes = this.aligner.refinePoseAgainstGrid(
        contourPreFit.alignedPose,
        this.camPositionsScratch,
        this.camNormalsScratch,
        this.surfelConfScratch,
        rgba,
        ptRes.gridCols,
        ptRes.gridRows,
        step,
        w,
        this.cubeGrid,
        lockTranslation
      );
      alignedPose = alignRes.pose;
      if (alignRes.residualCm > 0) {
        residualCm = alignRes.residualCm;
      }
      icpInliers = Math.max(icpInliers, alignRes.icpInliers);
    }

    // 5. Final Contour-Fit Gate verification & commitment into 3D Contour Memory
    const finalFit = this.aligner.evaluateAndRefineContourFit(
      alignedPose,
      contourMask,
      this.camPositionsScratch,
      this.surfelConfScratch,
      ptRes.gridCols,
      ptRes.gridRows,
      step,
      w,
      h,
      kfId,
      config.minContourFit,
      config.requireContourFit,
      lockTranslation,
      true,
      orbRes.matched
    );

    alignedPose = finalFit.alignedPose;
    if (config.scan360Type !== 'object') {
      // Keep stationary/handheld room drift bounded so single-wall depth shifts can't launch the camera meters off-center
      alignedPose.x = Math.max(-0.55, Math.min(0.55, alignedPose.x));
      alignedPose.y = Math.max(-0.35, Math.min(0.35, alignedPose.y));
      alignedPose.z = Math.max(-0.55, Math.min(0.55, alignedPose.z));
      if (!gyroUsed) {
        alignedPose.roll = Math.max(-0.18, Math.min(0.18, alignedPose.roll));
      }
    }
    this.lastContourFitScore = finalFit.fitScore;
    this.lastAlignmentResidualCm = residualCm;

    if (config.requireContourFit && !finalFit.accepted) {
      this.contourRejectedCount++;
      this.emitSpaceUpdated();
      return {
        accepted: false,
        droppedFast: false,
        fitScore: finalFit.fitScore,
        alignedPose,
        residualCm,
        icpInliers,
        keyframeCount: this.keyframeCount,
        cubeCellCount: this.cubeGrid.getCellCount(),
        anchoredEdgeCount: finalFit.anchoredCount,
        contourAcceptedCount: this.contourAcceptedCount,
        contourRejectedCount: this.contourRejectedCount,
      };
    }

    this.contourAcceptedCount++;
    this.orbMatcher.commitKeyframe(kfId, alignedPose, orbFeatures);
    poseToMatrix(alignedPose, _mat4);
    const m = _mat4.elements;
    const isObjectMode = config.scan360Type === 'object';
    const gridCols = ptRes.gridCols;
    const gridRows = ptRes.gridRows;

    for (let gy = 0; gy < gridRows; gy++) {
      const py = gy * step;
      const nyCentered = (py / Math.max(1, h - 1)) * 2 - 1;
      const rowOffset = py * w;
      for (let gx = 0; gx < gridCols; gx++) {
        const px = gx * step;
        const nxCentered = (px / Math.max(1, w - 1)) * 2 - 1;
        const idx = rowOffset + px;
        const pIdx = gy * gridCols + gx;
        const conf = this.surfelConfScratch[pIdx];
        if (conf <= 0) continue;

        const edgeType = sampleContourMaskBlock(contourMask, px, py, step, w, h);
        const isContour = edgeType > 0;
        if (config.edgesOnlyMode && !isContour) continue;

        const radial2 = nxCentered * nxCentered + nyCentered * nyCentered;
        const Z = this.metricZScratch[idx];
        if (isObjectMode && (Z > 2.6 || radial2 > 0.85)) continue;

        const vIdx = pIdx * 3;
        const cxp = this.camPositionsScratch[vIdx];
        const cyp = this.camPositionsScratch[vIdx + 1];
        const czp = this.camPositionsScratch[vIdx + 2];

        const wx = m[0] * cxp + m[4] * cyp + m[8] * czp + m[12];
        const wy = m[1] * cxp + m[5] * cyp + m[9] * czp + m[13];
        const wz = m[2] * cxp + m[6] * cyp + m[10] * czp + m[14];

        const ncx = this.camNormalsScratch[vIdx];
        const ncy = this.camNormalsScratch[vIdx + 1];
        const ncz = this.camNormalsScratch[vIdx + 2];
        const nwx = m[0] * ncx + m[4] * ncy + m[8] * ncz;
        const nwy = m[1] * ncx + m[5] * ncy + m[9] * ncz;
        const nwz = m[2] * ncx + m[6] * ncy + m[10] * ncz;

        const rIdx = idx * 4;
        const cr = rgba[rIdx] / 255;
        const cg = rgba[rIdx + 1] / 255;
        const cb = rgba[rIdx + 2] / 255;

        this.cubeGrid.fusePoint(
          wx,
          wy,
          wz,
          cr,
          cg,
          cb,
          isContour,
          kfId,
          nwx,
          nwy,
          nwz,
          conf * (edgeType === 2 ? 3.2 : 2.2),
          this.surfelRadiusScratch[pIdx]
        );
      }
    }

    if (kfId % 3 === 0) {
      this.cubeGrid.pruneStrayNoise(kfId, 2);
      if (!config.edgesOnlyMode) {
        this.cubeGrid.refineSurfelsAndNormals(false);
      }
    }

    this.savedCameraPath.push({
      id: kfId,
      timestamp: Date.now(),
      pose: { ...alignedPose },
      gyroUsed,
      contourCount,
      fusedCells: this.cubeGrid.getCellCount(),
    });
    if (this.savedCameraPath.length > MAX_PATH_POINTS) {
      this.savedCameraPath.shift();
    }
    this.updateCameraPathLine();

    const kfMat = new THREE.LineBasicMaterial({
      color: gyroUsed ? 0xf59e0b : 0x38bdf8,
      transparent: true,
      opacity: 0.42,
    });
    const marker = new THREE.LineSegments(this.frustumGeo, kfMat);
    marker.position.set(alignedPose.x, alignedPose.y, alignedPose.z);
    marker.rotation.set(alignedPose.pitch, alignedPose.yaw, alignedPose.roll, 'YXZ');
    marker.scale.setScalar(0.62);
    this.keyframeGroup.add(marker);
    this.keyframeCount = kfId;

    if (kfId % 2 === 0 || this.renderMode === 'mesh' || this.renderMode === 'wireframe') {
      this.rebuildUnifiedMesh();
    }

    if (this.keyframeGroup.children.length > 64) {
      const oldest = this.keyframeGroup.children[0] as THREE.LineSegments;
      (oldest.material as THREE.Material).dispose();
      this.keyframeGroup.remove(oldest);
    }

    this.syncFromCubeGrid();

    return {
      accepted: true,
      droppedFast: false,
      fitScore: finalFit.fitScore,
      alignedPose,
      residualCm,
      icpInliers,
      keyframeCount: this.keyframeCount,
      cubeCellCount: this.cubeGrid.getCellCount(),
      anchoredEdgeCount: finalFit.anchoredCount,
      contourAcceptedCount: this.contourAcceptedCount,
      contourRejectedCount: this.contourRejectedCount,
    };
  }

  private appendKeyframeToSpace(
    frame: DepthFrame,
    config: ScanConfig,
    liveCount: number,
    gyroUsed: boolean
  ): void {
    const step = Math.max(1, Math.round(config.densityStep));
    const kfId = this.keyframeCount + 1;
    const lockTranslation = config.scan360Type !== 'object';
    const intrinsics = createCameraIntrinsics(frame.width, frame.height, 54);

    const orbFeatures = this.orbMatcher.extractOrbFeatures(
      frame.rgba,
      frame.width,
      frame.height,
      this.metricZScratch,
      intrinsics
    );
    const orbRes = this.orbMatcher.registerWithORB(frame.pose, orbFeatures, lockTranslation);
    const seedPose = orbRes.matched ? orbRes.alignedPose : frame.pose;

    const fitRes = this.aligner.evaluateAndRefineContourFit(
      seedPose,
      frame.contourMask,
      this.camPositionsScratch,
      this.surfelConfScratch,
      this.lastGridCols,
      this.lastGridRows,
      step,
      frame.width,
      frame.height,
      kfId,
      config.minContourFit,
      config.requireContourFit,
      lockTranslation,
      true,
      orbRes.matched
    );

    this.lastContourFitScore = fitRes.fitScore;
    if (orbRes.matched) {
      this.lastAlignmentResidualCm = orbRes.residualCm;
    }
    if (config.requireContourFit && !fitRes.accepted) {
      this.contourRejectedCount++;
      this.emitSpaceUpdated();
      return;
    }

    this.contourAcceptedCount++;
    const pose = fitRes.alignedPose;
    this.orbMatcher.commitKeyframe(kfId, pose, orbFeatures);
    poseToMatrix(pose, _mat4);
    const m = _mat4.elements;
    const stride = liveCount > 9000 && !config.edgesOnlyMode ? 2 : 1;

    for (let i = 0; i < liveCount; i += stride) {
      if (this.liveForeground[i] === 0) continue;
      const isContour = this.liveContours[i] === 1;
      if (config.edgesOnlyMode && !isContour) continue;
      const conf = this.surfelConfScratch[i];
      if (conf <= 0) continue;

      const src = i * 3;
      const cxp = this.camPositionsScratch[src];
      const cyp = this.camPositionsScratch[src + 1];
      const czp = this.camPositionsScratch[src + 2];

      const wx = m[0] * cxp + m[4] * cyp + m[8] * czp + m[12];
      const wy = m[1] * cxp + m[5] * cyp + m[9] * czp + m[13];
      const wz = m[2] * cxp + m[6] * cyp + m[10] * czp + m[14];

      const ncx = this.camNormalsScratch[src];
      const ncy = this.camNormalsScratch[src + 1];
      const ncz = this.camNormalsScratch[src + 2];
      const nwx = m[0] * ncx + m[4] * ncy + m[8] * ncz;
      const nwy = m[1] * ncx + m[5] * ncy + m[9] * ncz;
      const nwz = m[2] * ncx + m[6] * ncy + m[10] * ncz;

      this.cubeGrid.fusePoint(
        wx,
        wy,
        wz,
        this.liveColors[src],
        this.liveColors[src + 1],
        this.liveColors[src + 2],
        isContour,
        kfId,
        nwx,
        nwy,
        nwz,
        conf * 1.8,
        this.surfelRadiusScratch[i]
      );
    }

    this.savedCameraPath.push({
      id: kfId,
      timestamp: Date.now(),
      pose: { ...pose },
      gyroUsed,
      contourCount: frame.contourCount,
      fusedCells: this.cubeGrid.getCellCount(),
    });
    if (this.savedCameraPath.length > MAX_PATH_POINTS) {
      this.savedCameraPath.shift();
    }
    this.updateCameraPathLine();
    this.syncFromCubeGrid();

    const kfMat = new THREE.LineBasicMaterial({
      color: gyroUsed ? 0xf59e0b : 0x38bdf8,
      transparent: true,
      opacity: 0.42,
    });
    const marker = new THREE.LineSegments(this.frustumGeo, kfMat);
    marker.position.set(pose.x, pose.y, pose.z);
    marker.rotation.set(pose.pitch, pose.yaw, pose.roll, 'YXZ');
    marker.scale.setScalar(0.62);
    this.keyframeGroup.add(marker);
    this.keyframeCount = kfId;

    if (kfId % 2 === 0 || this.renderMode === 'mesh' || this.renderMode === 'wireframe') {
      this.rebuildUnifiedMesh();
    }

    if (this.keyframeGroup.children.length > 64) {
      const oldest = this.keyframeGroup.children[0] as THREE.LineSegments;
      (oldest.material as THREE.Material).dispose();
      this.keyframeGroup.remove(oldest);
    }
  }

  private emitSpaceUpdated(): void {
    this.onSpaceUpdatedCb?.({
      cubeCellCount: this.cubeGrid.getCellCount(),
      contourCellCount: this.contourCount,
      keyframeCount: this.keyframeCount,
      contourFitScore: this.lastContourFitScore,
      contourAcceptedCount: this.contourAcceptedCount,
      contourRejectedCount: this.contourRejectedCount,
      droppedFastCount: this.droppedFastCount,
      anchoredEdgeCount: this.aligner.getAnchoredEdgeCount(),
      meshTriangleCount: this.unifiedMeshData?.triangleCount ?? 0,
      meshReductionPct: this.unifiedMeshData?.reductionPct ?? 0,
      roomDimensions: this.roomDimensions,
    });
  }

  private syncFromCubeGrid(): void {
    if (this.faceGenActive) return;

    const { pointCount, contourCount, dimensions } = this.cubeGrid.writeBuffers(
      this.accumPositions,
      this.accumColors,
      this.contourPositions,
      MAX_ACCUM_POINTS,
      MAX_CONTOUR_POINTS
    );

    this.accumCount = pointCount;
    this.contourCount = contourCount;
    this.roomDimensions = dimensions;

    (this.accumGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.accumGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    this.accumGeo.setDrawRange(0, pointCount);
    this.accumPoints.visible = this.renderMode === 'points' && pointCount > 0;
    this.livePoints.visible = this.renderMode === 'points' && pointCount === 0;

    (this.contourGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    this.contourGeo.setDrawRange(0, contourCount);
    this.contourPoints.visible = this.showRoomBounds && contourCount > 0;

    if (dimensions) {
      this.roomBoundsBox.min.set(dimensions.minX, dimensions.minY, dimensions.minZ);
      this.roomBoundsBox.max.set(dimensions.maxX, dimensions.maxY, dimensions.maxZ);
      this.roomBoundsHelper.visible = this.showRoomBounds;
    } else {
      this.roomBoundsHelper.visible = false;
    }

    if (this.renderMode === 'voxels') {
      this.rebuildVoxels(this.lastVoxelSize);
    } else if (this.renderMode === 'splats') {
      this.rebuildSplats();
    } else if (this.renderMode === 'mesh' || this.renderMode === 'wireframe') {
      this.rebuildUnifiedMesh();
    }

    this.emitSpaceUpdated();
  }

  private rebuildSplats(): void {
    if (!this.packedSplats || !this.splatMesh) return;
    const packedArr = this.packedSplats.ensureSplats(MAX_SPARK_SPLATS);
    const totalCells = this.cubeGrid.getCellCount();
    let count = 0;

    if (totalCells > 0) {
      const skip = totalCells > MAX_SPARK_SPLATS ? Math.ceil(totalCells / MAX_SPARK_SPLATS) : 1;
      let idx = 0;

      for (const cell of this.cubeGrid.getCells()) {
        if (idx++ % skip !== 0 && cell.viewCount < 2 && cell.edgeScore < 0.4) continue;
        if (count >= MAX_SPARK_SPLATS) break;

        _splatNormal.set(cell.nx, cell.ny, cell.nz).normalize();
        _splatQuat.setFromUnitVectors(_zAxis, _splatNormal);
        const sRadius = Math.max(
          this.lastVoxelSize * 0.56,
          Math.min(0.052, cell.radius * 1.15)
        );
        const opacity = Math.min(0.98, 0.88 + cell.viewCount * 0.04 + cell.weight * 0.02);

        setPackedSplat(
          packedArr,
          count,
          cell.x,
          cell.y,
          cell.z,
          sRadius,
          sRadius,
          0,
          _splatQuat.x,
          _splatQuat.y,
          _splatQuat.z,
          _splatQuat.w,
          opacity,
          cell.r,
          cell.g,
          cell.b
        );
        count++;
      }
    } else {
      for (let i = 0; i < this.liveCount && count < MAX_SPARK_SPLATS; i++) {
        if (this.liveForeground[i] === 0) continue;
        const i3 = i * 3;
        _splatNormal
          .set(this.liveNormals[i3], this.liveNormals[i3 + 1], this.liveNormals[i3 + 2])
          .normalize();
        _splatQuat.setFromUnitVectors(_zAxis, _splatNormal);
        const sRadius = Math.max(
          0.012,
          Math.min(0.052, (this.surfelRadiusScratch[i] || 0.02) * 1.15)
        );

        setPackedSplat(
          packedArr,
          count,
          this.livePositions[i3],
          this.livePositions[i3 + 1],
          this.livePositions[i3 + 2],
          sRadius,
          sRadius,
          0,
          _splatQuat.x,
          _splatQuat.y,
          _splatQuat.z,
          _splatQuat.w,
          0.92,
          this.liveColors[i3],
          this.liveColors[i3 + 1],
          this.liveColors[i3 + 2]
        );
        count++;
      }
    }

    this.packedSplats.numSplats = count;
    this.packedSplats.needsUpdate = true;
    this.splatMesh.numSplats = count;
    this.splatMesh.updateGenerator();
    this.sparkRenderer?.setDirty();
  }

  private updateCameraPathLine(): void {
    const count = Math.min(this.savedCameraPath.length, MAX_PATH_POINTS);
    for (let i = 0; i < count; i++) {
      const p = this.savedCameraPath[i].pose;
      const i3 = i * 3;
      this.cameraPathPositions[i3] = p.x;
      this.cameraPathPositions[i3 + 1] = p.y;
      this.cameraPathPositions[i3 + 2] = p.z;
    }
    (this.cameraPathGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    this.cameraPathGeo.setDrawRange(0, count);
    this.cameraPathLine.visible = this.showCameraPath && count > 1;
  }

  private rebuildVoxels(voxelSize: number): void {
    const cSize = Math.max(0.03, voxelSize);
    const totalCells = this.cubeGrid.getCellCount();

    if (totalCells > 0) {
      let count = 0;
      const skip = totalCells > MAX_VOXELS ? Math.ceil(totalCells / MAX_VOXELS) : 1;
      let idx = 0;
      for (const cell of this.cubeGrid.getCells()) {
        if (idx++ % skip !== 0 && cell.edgeScore < 0.4) continue;
        if (count >= MAX_VOXELS) break;
        _dummyObj.position.set(cell.x, cell.y, cell.z);
        _dummyObj.scale.setScalar(cSize * 0.98);
        _dummyObj.updateMatrix();
        this.voxelMesh.setMatrixAt(count, _dummyObj.matrix);

        _tmpColor.setRGB(cell.r, cell.g, cell.b);
        this.voxelMesh.setColorAt(count, _tmpColor);
        count++;
      }

      this.voxelCount = count;
      this.voxelMesh.count = count;
      this.voxelMesh.instanceMatrix.needsUpdate = true;
      if (this.voxelMesh.instanceColor) {
        this.voxelMesh.instanceColor.needsUpdate = true;
      }
      return;
    }

    // Live preview before first keyframe is captured: render dense live cubes
    this.voxelMap.clear();
    let count = 0;
    const total = this.liveCount;
    for (let i = 0; i < total && count < MAX_VOXELS; i++) {
      if (this.liveForeground[i] === 0) continue;
      const i3 = i * 3;
      const gx = Math.round(this.livePositions[i3] / cSize);
      const gy = Math.round(this.livePositions[i3 + 1] / cSize);
      const gz = Math.round(this.livePositions[i3 + 2] / cSize);
      const key = `${gx},${gy},${gz}`;
      if (this.voxelMap.has(key)) continue;
      this.voxelMap.set(key, count);

      _dummyObj.position.set(gx * cSize, gy * cSize, gz * cSize);
      _dummyObj.scale.setScalar(cSize * 0.98);
      _dummyObj.updateMatrix();
      this.voxelMesh.setMatrixAt(count, _dummyObj.matrix);

      _tmpColor.setRGB(
        this.liveColors[i3],
        this.liveColors[i3 + 1],
        this.liveColors[i3 + 2]
      );
      this.voxelMesh.setColorAt(count, _tmpColor);
      count++;
    }

    this.voxelCount = count;
    this.voxelMesh.count = count;
    this.voxelMesh.instanceMatrix.needsUpdate = true;
    if (this.voxelMesh.instanceColor) {
      this.voxelMesh.instanceColor.needsUpdate = true;
    }
  }

  private rebuildMeshIndices(): void {
    const gridCols = this.lastGridCols;
    const gridRows = this.lastGridRows;
    if (gridCols < 2 || gridRows < 2) return;

    let iCount = 0;
    const maxJump = 0.42 * this.lastDepthScale;
    for (let gy = 0; gy < gridRows - 1; gy++) {
      for (let gx = 0; gx < gridCols - 1; gx++) {
        const a = gy * gridCols + gx;
        const b = a + 1;
        const c = a + gridCols;
        const d = c + 1;

        const az = this.meshPositions[a * 3 + 2];
        const bz = this.meshPositions[b * 3 + 2];
        const cz = this.meshPositions[c * 3 + 2];
        const dz = this.meshPositions[d * 3 + 2];

        if (
          Math.abs(az - bz) < maxJump &&
          Math.abs(az - cz) < maxJump &&
          Math.abs(bz - cz) < maxJump
        ) {
          this.meshIndices[iCount++] = a;
          this.meshIndices[iCount++] = c;
          this.meshIndices[iCount++] = b;
        }
        if (
          Math.abs(bz - dz) < maxJump &&
          Math.abs(cz - dz) < maxJump &&
          Math.abs(bz - cz) < maxJump
        ) {
          this.meshIndices[iCount++] = b;
          this.meshIndices[iCount++] = c;
          this.meshIndices[iCount++] = d;
        }
      }
    }
    this.meshIndexCount = iCount;
    (this.meshGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.meshGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    this.meshGeo.getIndex()!.needsUpdate = true;
    this.meshGeo.setDrawRange(0, iCount);
    this.meshGeo.computeVertexNormals();
  }

  exportPLY(): Blob {
    if (this.faceGenActive && this.faceVertexCount > 0) {
      return exportPointCloudToPLY(this.meshPositions, this.meshColors, this.faceVertexCount);
    }
    if (this.accumCount > 0) {
      return exportPointCloudToPLY(this.accumPositions, this.accumColors, this.accumCount);
    }
    return exportPointCloudToPLY(this.livePositions, this.liveColors, this.liveCount);
  }

  exportOBJ(): Blob {
    if (this.faceGenActive && this.faceVertexCount > 0 && this.faceIndexCount > 0) {
      return exportMeshToOBJ(
        this.meshPositions,
        this.meshColors,
        this.faceVertexCount,
        this.meshIndices,
        this.faceIndexCount,
        this.faceNormals ?? undefined,
        'matrix_depth_field_face'
      );
    }

    if (this.cubeGrid.getCellCount() > 0) {
      const unified = this.unifiedMeshData ?? this.rebuildUnifiedMesh();
      if (unified && unified.vertexCount > 0 && unified.triangleCount > 0) {
        return exportMeshToOBJ(
          unified.positions,
          unified.colors,
          unified.vertexCount,
          unified.indices,
          unified.indices.length,
          unified.normals,
          'matrix_depth_field_unified'
        );
      }
    }

    if (this.meshIndexCount === 0 && this.meshVertCount > 0) {
      this.rebuildMeshIndices();
    }
    return exportMeshToOBJ(
      this.meshPositions,
      this.meshColors,
      this.meshVertCount,
      this.meshIndices,
      this.meshIndexCount
    );
  }

  exportSplat(): Blob {
    const splats: {
      x: number;
      y: number;
      z: number;
      sx: number;
      sy: number;
      sz: number;
      r: number;
      g: number;
      b: number;
      a: number;
      qx: number;
      qy: number;
      qz: number;
      qw: number;
    }[] = [];

    if (this.cubeGrid.getCellCount() > 0) {
      for (const cell of this.cubeGrid.getCells()) {
        _splatNormal.set(cell.nx, cell.ny, cell.nz).normalize();
        _splatQuat.setFromUnitVectors(_zAxis, _splatNormal);
        const sRadius = Math.max(0.014, Math.min(0.068, cell.radius));
        splats.push({
          x: cell.x,
          y: cell.y,
          z: cell.z,
          sx: sRadius,
          sy: sRadius,
          sz: 0.004,
          r: cell.r,
          g: cell.g,
          b: cell.b,
          a: Math.min(0.98, 0.8 + cell.viewCount * 0.06 + cell.weight * 0.02),
          qx: _splatQuat.x,
          qy: _splatQuat.y,
          qz: _splatQuat.z,
          qw: _splatQuat.w,
        });
      }
    } else {
      for (let i = 0; i < this.liveCount; i++) {
        if (this.liveForeground[i] === 0) continue;
        const i3 = i * 3;
        _splatNormal
          .set(this.liveNormals[i3], this.liveNormals[i3 + 1], this.liveNormals[i3 + 2])
          .normalize();
        _splatQuat.setFromUnitVectors(_zAxis, _splatNormal);
        const sRadius = Math.max(0.014, Math.min(0.068, this.surfelRadiusScratch[i] || 0.028));
        splats.push({
          x: this.livePositions[i3],
          y: this.livePositions[i3 + 1],
          z: this.livePositions[i3 + 2],
          sx: sRadius,
          sy: sRadius,
          sz: 0.004,
          r: this.liveColors[i3],
          g: this.liveColors[i3 + 1],
          b: this.liveColors[i3 + 2],
          a: 0.92,
          qx: _splatQuat.x,
          qy: _splatQuat.y,
          qz: _splatQuat.z,
          qw: _splatQuat.w,
        });
      }
    }

    return exportGaussianSplatBinary(splats);
  }

  private tick = (): void => {
    if (this.disposed) return;

    const delta = Math.min(0.1, this.clock.getDelta());

    if (this.transitionActive) {
      const lambda = 6.5;
      this.camera.position.x = THREE.MathUtils.damp(this.camera.position.x, _camGoalPos.x, lambda, delta);
      this.camera.position.y = THREE.MathUtils.damp(this.camera.position.y, _camGoalPos.y, lambda, delta);
      this.camera.position.z = THREE.MathUtils.damp(this.camera.position.z, _camGoalPos.z, lambda, delta);

      this.controls.target.x = THREE.MathUtils.damp(this.controls.target.x, _camGoalTarget.x, lambda, delta);
      this.controls.target.y = THREE.MathUtils.damp(this.controls.target.y, _camGoalTarget.y, lambda, delta);
      this.controls.target.z = THREE.MathUtils.damp(this.controls.target.z, _camGoalTarget.z, lambda, delta);

      if (
        this.camera.position.distanceTo(_camGoalPos) < 0.015 &&
        this.controls.target.distanceTo(_camGoalTarget) < 0.015
      ) {
        this.transitionActive = false;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    if (this.isSoftwareGl) {
      this.afterDraw(this.tick);
    } else {
      this.frameId = requestAnimationFrame(this.tick);
    }
  };

  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) return;
      const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
      if (state === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 80);
      }
    };
    this.frameId = window.setTimeout(poll, 5);
  }

  private updateEraserCursor(clientX: number, clientY: number): boolean {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);

    if (this.renderMode === 'splats' && this.splatMesh && this.splatMesh.numSplats > 0) {
      const hits = this.raycaster.intersectObject(this.splatMesh, false);
      if (hits.length > 0) {
        this.eraserCursorMesh.position.copy(hits[0].point);
        return true;
      }
    }

    if (this.renderMode === 'voxels' && this.voxelCount > 0) {
      const hits = this.raycaster.intersectObject(this.voxelMesh, false);
      if (hits.length > 0) {
        this.eraserCursorMesh.position.copy(hits[0].point);
        return true;
      }
    }

    if ((this.renderMode === 'mesh' || this.renderMode === 'wireframe') && this.accumMeshGroup.children.length > 0) {
      const hits = this.raycaster.intersectObjects(this.accumMeshGroup.children, false);
      if (hits.length > 0) {
        this.eraserCursorMesh.position.copy(hits[0].point);
        return true;
      }
    }

    if (this.accumCount > 0) {
      const hits = this.raycaster.intersectObject(this.accumPoints, false);
      if (hits.length > 0) {
        this.eraserCursorMesh.position.copy(hits[0].point);
        return true;
      }
    }

    // Fallback: intersect plane facing camera at controls.target
    this.camera.getWorldDirection(_vec3);
    this.dragPlane.setFromNormalAndCoplanarPoint(_vec3, this.controls.target);
    const hit = this.raycaster.ray.intersectPlane(this.dragPlane, this.rayHitVec);
    if (hit) {
      this.eraserCursorMesh.position.copy(this.rayHitVec);
      return true;
    }
    return false;
  }

  private handlePointerDown = (event: PointerEvent): void => {
    if (!this.eraserActive || event.button !== 0) return;
    this.eraserDragging = true;
    if (this.updateEraserCursor(event.clientX, event.clientY)) {
      const p = this.eraserCursorMesh.position;
      const removed = this.cubeGrid.eraseWithinSphere(p.x, p.y, p.z, this.eraserRadius);
      const removedAnchors = this.aligner.eraseContoursWithinSphere(
        p.x,
        p.y,
        p.z,
        this.eraserRadius
      );
      if (removed > 0 || removedAnchors > 0) this.syncFromCubeGrid();
    }
  };

  private handlePointerMove = (event: PointerEvent): void => {
    if (!this.eraserActive) return;
    if (this.updateEraserCursor(event.clientX, event.clientY) && this.eraserDragging) {
      const p = this.eraserCursorMesh.position;
      const removed = this.cubeGrid.eraseWithinSphere(p.x, p.y, p.z, this.eraserRadius);
      const removedAnchors = this.aligner.eraseContoursWithinSphere(
        p.x,
        p.y,
        p.z,
        this.eraserRadius
      );
      if (removed > 0 || removedAnchors > 0) this.syncFromCubeGrid();
    }
  };

  private handlePointerUp = (): void => {
    this.eraserDragging = false;
  };

  private handleResize = (): void => {
    if (this.disposed) return;
    const width = this.container.clientWidth || window.innerWidth;
    const height = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  };

  private handleContextLost = (event: Event): void => {
    event.preventDefault();
    this.onContextLostCb?.(true);
  };

  private handleContextRestored = (): void => {
    this.onContextLostCb?.(false);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);
    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('pointerup', this.handlePointerUp);
    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.handlePointerDown);
    dom.removeEventListener('pointermove', this.handlePointerMove);
    dom.removeEventListener('webglcontextlost', this.handleContextLost);
    dom.removeEventListener('webglcontextrestored', this.handleContextRestored);

    this.controls.dispose();
    this.splatMesh?.dispose();
    this.packedSplats?.dispose();
    this.sparkRenderer?.dispose();
    this.livePointsGeo.dispose();
    this.livePointsMat.dispose();
    this.accumGeo.dispose();
    this.contourGeo.dispose();
    this.contourMat.dispose();
    this.cameraPathGeo.dispose();
    (this.cameraPathLine.material as THREE.Material).dispose();
    this.eraserCursorMesh.geometry.dispose();
    (this.eraserCursorMesh.material as THREE.Material).dispose();
    this.meshGeo.dispose();
    this.unifiedMeshGeo.dispose();
    this.meshMat.dispose();
    this.wireframeMat.dispose();
    this.voxelMesh.geometry.dispose();
    (this.voxelMesh.material as THREE.Material).dispose();
    this.frustumGeo.dispose();
    this.frustumMat.dispose();
    this.clearAccumulatedSpace();

    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
