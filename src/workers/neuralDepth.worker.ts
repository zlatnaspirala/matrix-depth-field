import { env, pipeline, RawImage, type DepthEstimationPipeline } from '@huggingface/transformers';

// Avoid attempting local /models lookup when hosted in browser preview
env.allowLocalModels = false;

let estimator: DepthEstimationPipeline | null = null;
let activeBackend: 'webgpu' | 'wasm' = 'wasm';
let isLoading = false;

const postWorkerMessage = (msg: unknown, transfer?: Transferable[]) => {
  const workerSelf = self as unknown as {
    postMessage(data: unknown, transfer?: Transferable[]): void;
  };
  if (transfer && transfer.length > 0) {
    workerSelf.postMessage(msg, transfer);
  } else {
    workerSelf.postMessage(msg);
  }
};

async function detectWebGpu(): Promise<boolean> {
  try {
    const nav = self.navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown | null> };
    };
    if (!nav?.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function ensurePipeline(): Promise<DepthEstimationPipeline> {
  if (estimator) return estimator;
  if (isLoading) {
    while (isLoading) {
      await new Promise((r) => setTimeout(r, 80));
    }
    if (estimator) return estimator;
  }

  isLoading = true;
  try {
    const hasGpu = await detectWebGpu();
    const modelId = 'onnx-community/depth-anything-v2-small';
    const fileProgress = new Map<string, number>();

    const onProgress = (info: { status?: string; file?: string; progress?: number }) => {
      if (info.status === 'progress' && info.file && typeof info.progress === 'number') {
        fileProgress.set(info.file, info.progress);
        let sum = 0;
        for (const v of fileProgress.values()) sum += v;
        const avg = Math.round(sum / Math.max(1, fileProgress.size));
        postWorkerMessage({ type: 'PROGRESS', progress: Math.max(1, Math.min(99, avg)) });
      }
    };

    try {
      activeBackend = hasGpu ? 'webgpu' : 'wasm';
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      estimator = (await (pipeline as any)('depth-estimation', modelId, {
        device: activeBackend,
        dtype: activeBackend === 'webgpu' ? 'fp16' : 'q8',
        progress_callback: onProgress,
      })) as DepthEstimationPipeline;
    } catch {
      activeBackend = 'wasm';
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      estimator = (await (pipeline as any)('depth-estimation', modelId, {
        device: 'wasm',
        dtype: 'q8',
        progress_callback: onProgress,
      })) as DepthEstimationPipeline;
    }

    postWorkerMessage({ type: 'READY', backend: activeBackend });
    return estimator;
  } finally {
    isLoading = false;
  }
}

self.addEventListener('message', async (event: MessageEvent) => {
  const msg = event.data as
    | { type: 'LOAD' }
    | { type: 'ESTIMATE'; frameId: number; rgbaBuffer: ArrayBuffer; width: number; height: number };

  if (msg.type === 'LOAD') {
    try {
      await ensurePipeline();
    } catch (err) {
      postWorkerMessage({
        type: 'ERROR',
        message: err instanceof Error ? err.message : 'Could not load AI depth model',
      });
    }
    return;
  }

  if (msg.type === 'ESTIMATE') {
    try {
      const pipe = await ensurePipeline();
      const t0 = performance.now();
      const pixels = new Uint8ClampedArray(msg.rgbaBuffer);
      const image = new RawImage(pixels, msg.width, msg.height, 4);
      const output = await pipe(image);
      const result = Array.isArray(output) ? output[0] : output;

      const tensor = result.predicted_depth;
      const raw = tensor.data as Float32Array;
      const outH = tensor.dims[tensor.dims.length - 2] ?? msg.height;
      const outW = tensor.dims[tensor.dims.length - 1] ?? msg.width;
      const len = outW * outH;

      // Preserve raw Depth Anything V2 relative disparity (1/Z) without per-frame min-max distortion
      // so MultiViewAligner can fit unified global scale & shift (1/Z = a * D + b) across keyframes!
      const rawDisparity = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        const v = raw[i];
        rawDisparity[i] = Number.isFinite(v) ? Math.max(0, v) : 0;
      }

      const latencyMs = Math.round(performance.now() - t0);
      postWorkerMessage(
        {
          type: 'DEPTH',
          frameId: msg.frameId,
          disparityBuffer: rawDisparity.buffer,
          width: outW,
          height: outH,
          latencyMs,
          backend: activeBackend,
        },
        [rawDisparity.buffer]
      );
    } catch (err) {
      postWorkerMessage({
        type: 'ERROR',
        message: err instanceof Error ? err.message : 'Depth inference failed',
      });
    }
  }
});
