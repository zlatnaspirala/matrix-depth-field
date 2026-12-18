export function exportPointCloudToPLY(
  positions: Float32Array,
  colors: Float32Array,
  pointCount: number
): Blob {
  const lines: string[] = [
    'ply',
    'format ascii 1.0',
    `element vertex ${pointCount}`,
    'property float x',
    'property float y',
    'property float z',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
    'end_header',
  ];

  for (let i = 0; i < pointCount; i++) {
    const i3 = i * 3;
    const x = positions[i3].toFixed(4);
    const y = positions[i3 + 1].toFixed(4);
    const z = positions[i3 + 2].toFixed(4);
    const r = Math.max(0, Math.min(255, Math.round(colors[i3] * 255)));
    const g = Math.max(0, Math.min(255, Math.round(colors[i3 + 1] * 255)));
    const b = Math.max(0, Math.min(255, Math.round(colors[i3 + 2] * 255)));
    lines.push(`${x} ${y} ${z} ${r} ${g} ${b}`);
  }

  return new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
}

export function exportMeshToOBJ(
  positions: Float32Array,
  colors: Float32Array,
  vertexCount: number,
  indices: Uint32Array,
  indexCount: number,
  normals?: Float32Array,
  objectName = 'matrix_depth_field_unified'
): Blob {
  const triCount = Math.floor(indexCount / 3);
  const lines: string[] = [
    '# matrix-depth-field Unified Connected 3D OBJ Export',
    `# Vertices: ${vertexCount} | Triangles: ${triCount}`,
    `o ${objectName}`,
  ];

  for (let i = 0; i < vertexCount; i++) {
    const i3 = i * 3;
    const x = positions[i3].toFixed(4);
    const y = positions[i3 + 1].toFixed(4);
    const z = positions[i3 + 2].toFixed(4);
    const r = Math.max(0, Math.min(1, colors[i3])).toFixed(3);
    const g = Math.max(0, Math.min(1, colors[i3 + 1])).toFixed(3);
    const b = Math.max(0, Math.min(1, colors[i3 + 2])).toFixed(3);
    lines.push(`v ${x} ${y} ${z} ${r} ${g} ${b}`);
  }

  const hasNormals = Boolean(normals && normals.length >= vertexCount * 3);
  if (hasNormals && normals) {
    for (let i = 0; i < vertexCount; i++) {
      const i3 = i * 3;
      lines.push(
        `vn ${normals[i3].toFixed(4)} ${normals[i3 + 1].toFixed(4)} ${normals[i3 + 2].toFixed(4)}`
      );
    }
  }

  for (let i = 0; i < triCount * 3; i += 3) {
    // OBJ uses 1-based indices
    const a = indices[i] + 1;
    const b = indices[i + 1] + 1;
    const c = indices[i + 2] + 1;
    if (hasNormals) {
      lines.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
    } else {
      lines.push(`f ${a} ${b} ${c}`);
    }
  }

  return new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
}

/**
 * Exports oriented Gaussian splats in the standard Antimatter15 32-byte binary `.splat`
 * format compatible with SparkJS, PlayCanvas SuperSplat, Luma, and WebGL GS viewers.
 */
export function exportGaussianSplatBinary(
  splats: {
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
  }[]
): Blob {
  const byteStride = 32;
  const buffer = new ArrayBuffer(splats.length * byteStride);
  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);

  for (let i = 0; i < splats.length; i++) {
    const s = splats[i];
    const fBase = i * 8;
    const bBase = i * 32;

    f32[fBase] = s.x;
    f32[fBase + 1] = s.y;
    f32[fBase + 2] = s.z;
    f32[fBase + 3] = s.sx;
    f32[fBase + 4] = s.sy;
    f32[fBase + 5] = s.sz;

    u8[bBase + 24] = Math.max(0, Math.min(255, Math.round(s.r * 255)));
    u8[bBase + 25] = Math.max(0, Math.min(255, Math.round(s.g * 255)));
    u8[bBase + 26] = Math.max(0, Math.min(255, Math.round(s.b * 255)));
    u8[bBase + 27] = Math.max(0, Math.min(255, Math.round(s.a * 255)));

    // Normalize quaternion and encode [w, x, y, z] -> uint8(q * 128 + 128)
    const len = Math.hypot(s.qx, s.qy, s.qz, s.qw) || 1;
    u8[bBase + 28] = Math.max(0, Math.min(255, Math.round((s.qw / len) * 128 + 128)));
    u8[bBase + 29] = Math.max(0, Math.min(255, Math.round((s.qx / len) * 128 + 128)));
    u8[bBase + 30] = Math.max(0, Math.min(255, Math.round((s.qy / len) * 128 + 128)));
    u8[bBase + 31] = Math.max(0, Math.min(255, Math.round((s.qz / len) * 128 + 128)));
  }

  return new Blob([buffer], { type: 'application/octet-stream' });
}

