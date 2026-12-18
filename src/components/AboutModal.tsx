import { ExternalLink, X } from 'lucide-react';

interface AboutModalProps {
  open: boolean;
  onClose: () => void;
}

const ARCHITECTURE_CREDITS = [
  {
    name: 'Depth Anything V2',
    author: 'Lihe Yang et al. · HKU / TikTok',
    role: 'Monocular DINOv2 + DPT disparity inference running in-browser via WebGPU/WASM, unified across keyframes with affine scale-shift alignment (1/Z = a·D + b).',
    url: 'https://github.com/DepthAnything/Depth-Anything-V2',
  },
  {
    name: 'MUSt3R',
    author: 'NAVER LABS Europe',
    role: 'Shared global multi-view coordinate design & Point-to-Plane ICP 6-DoF registration locking camera frames onto the persistent 3D spatial map.',
    url: 'https://github.com/naver/must3r',
  },
  {
    name: 'COLMAP',
    author: 'Johannes Schönberger · ETH Zurich (BSD-3-Clause)',
    role: 'Pinhole Structure-from-Motion kinematics, MAD outlier-rejected optical flow, and multi-view depth-consistency & silhouette edge culling.',
    url: 'https://github.com/colmap/colmap',
  },
  {
    name: 'AliceVision / Meshroom',
    author: 'AliceVision Association',
    role: 'Multi-view photometric & geometric consistency validation, bilateral surfel normal smoothing, and volumetric surface reconstruction.',
    url: 'https://alicevision.org/',
  },
  {
    name: 'JSFeat · ml-matrix',
    author: 'Eugene Zatepyakin · Michaël Zasso (MIT License)',
    role: 'FAST corner detection, 256-bit ORB descriptor extraction, Hamming matching, and SVD 3D-3D Kabsch RANSAC registration for 360° room loop closure.',
    url: 'https://github.com/inspirit/jsfeat',
  },
  {
    name: 'MediaPipe Face Landmarker',
    author: 'Google MediaPipe (Apache-2.0)',
    role: '478-landmark 3D canonical face mesh generator with 854 manifold triangles and 52 ARKit expression blendshapes for real-time Face Gen.',
    url: 'https://github.com/google-ai-edge/mediapipe',
  },
  {
    name: 'Spark 3DGS · Transformers.js · Three.js',
    author: 'World Labs · Hugging Face · Three.js Authors',
    role: 'Surface-aligned 3D Gaussian Splatting WebGL renderer, browser ONNX runtime execution, and unified deduplicated .OBJ / .SPLAT / .PLY / .JSON export.',
    url: 'https://github.com/sparkjsdev/spark',
  },
];

export function AboutModal({ open, onClose }: AboutModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      onClick={onClose}
    >
      <div
        className="max-h-[88vh] w-full max-w-xl overflow-y-auto rounded-xl border border-white/15 bg-[#0b0f17] p-5 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header with 512x512 App Icon */}
        <div className="flex items-start justify-between gap-4 border-b border-white/10 pb-4">
          <div className="flex items-center gap-3.5">
            <img
              src="/icon-512x512.png"
              alt="matrix-depth-field app icon"
              width={56}
              height={56}
              referrerPolicy="no-referrer"
              className="h-14 w-14 rounded-xl border border-white/10 object-cover shrink-0"
            />
            <div>
              <h2 className="text-base font-semibold tracking-tight text-slate-100">
                matrix-depth-field
              </h2>
              <p className="mt-0.5 text-xs text-cyan-300/90">
                Browser Neural-MVS & 2D Gaussian Splatting Scanner
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close about dialog"
            className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:bg-white/10 hover:text-white whitespace-nowrap shrink-0"
          >
            <X className="h-3.5 w-3.5" />
            <span>Close</span>
          </button>
        </div>

        {/* Architecture Overview */}
        <div className="mt-4 space-y-2 text-xs leading-relaxed text-slate-300">
          <p>
            <strong className="text-slate-100">matrix-depth-field</strong> unifies the core ideas
            from the top open-source AI depth estimation, Structure-from-Motion (SfM), Multi-View
            Stereo (MVS), and 3D Gaussian Splatting pipelines into a real-time client-side engine
            using only your camera (and mobile gyroscope when available).
          </p>
          <p className="text-slate-400">
            Rather than relying on uncalibrated single-frame clouds, each frame is paired strictly by
            timestamp with Depth Anything V2 disparity, tracked with JSFeat 256-bit ORB descriptors
            + ml-matrix SVD Kabsch RANSAC loop closure, aligned via MUSt3R-style 6-DoF Point-to-Plane
            ICP, filtered with COLMAP/AliceVision multi-view consistency checks, and rendered as
            oriented Gaussian surfels in Spark.
          </p>
        </div>

        {/* Credits & Open-Source Foundations */}
        <div className="mt-4">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Architecture Foundations & Credits
          </h3>
          <div className="mt-2.5 space-y-2">
            {ARCHITECTURE_CREDITS.map((item) => (
              <a
                key={item.name}
                href={item.url}
                target="_blank"
                rel="noopener noreferrer"
                className="block rounded-lg border border-white/10 bg-white/[0.03] p-3 transition-colors hover:border-cyan-400/35 hover:bg-white/[0.06]"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex flex-wrap items-baseline gap-2">
                    <span className="text-xs font-semibold text-slate-100">
                      {item.name}
                    </span>
                    <span className="text-[11px] text-cyan-300/80">
                      {item.author}
                    </span>
                  </div>
                  <ExternalLink className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                  {item.role}
                </p>
              </a>
            ))}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-3 text-[11px] text-slate-400">
          <span>Runs locally in WebGL2 / WebGPU / WASM — zero video uploaded</span>
          <a
            href="/icon-512x512.png"
            download="matrix-depth-field-icon-512x512.png"
            className="text-cyan-300 hover:text-cyan-200 underline underline-offset-2"
          >
            Download 512×512 App Icon
          </a>
        </div>
      </div>
    </div>
  );
}
