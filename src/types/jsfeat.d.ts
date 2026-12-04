declare module 'jsfeat' {
  export const U8_t: number;
  export const S32_t: number;
  export const F32_t: number;
  export const C1_t: number;
  export const C3_t: number;
  export const C4_t: number;
  export const COLOR_RGBA2GRAY: number;
  export const COLOR_RGB2GRAY: number;

  export class matrix_t {
    cols: number;
    rows: number;
    type: number;
    channel: number;
    data: Uint8Array | Int32Array | Float32Array | Float64Array;
    constructor(cols: number, rows: number, dataType: number);
    resize(cols: number, rows: number, ch?: number): void;
  }

  export class keypoint_t {
    x: number;
    y: number;
    score: number;
    level: number;
    angle: number;
    constructor(x?: number, y?: number, score?: number, level?: number, angle?: number);
  }

  export const imgproc: {
    grayscale(
      src: Uint8ClampedArray | Uint8Array,
      w: number,
      h: number,
      dst: matrix_t,
      code?: number
    ): void;
    gaussian_blur(src: matrix_t, dst: matrix_t, kernelSize: number, sigma?: number): void;
  };

  export const fast_corners: {
    set_threshold(threshold: number): number;
    detect(src: matrix_t, corners: keypoint_t[], border?: number): number;
  };

  export const orb: {
    describe(
      src: matrix_t,
      corners: keypoint_t[],
      count: number,
      descriptors: matrix_t
    ): void;
  };
}
