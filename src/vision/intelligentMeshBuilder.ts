import type { SpatialCubeCell, SpatialCubeGrid } from './spatialCubeGrid';

export interface UnifiedReducedMesh {
  positions: Float32Array;
  colors: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
  rawCellCount: number;
  removedDuplicates: number;
  reductionPct: number;
}

interface MergedVertex {
  index: number;
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
  nx: number;
  ny: number;
  nz: number;
  weight: number;
  isFeature: boolean;
  plane: 'X' | 'Y' | 'Z';
  iu: number;
  iv: number;
  id: number;
  stepFactor: number;
}

/**
 * Intelligent Multi-View Duplicate Mesh Remover & Connected OBJ Reconstructor:
 * 1. Removes double-layered wall shells & single-view ghost surfels via normal-ray dominance.
 * 2. Preserves corners, wall edges, and sharp curvature at full 1x resolution while adaptively
 *    reducing flat planar surfaces (walls/floors/ceilings) by 2x-3x without losing room corners.
 * 3. Welds adjacent wall corners across orthogonal tangent planes and stitches all views into
 *    ONE duplicate-free connected triangle mesh ready for viewport rendering and single-.OBJ export.
 */
export function buildUnifiedReducedMesh(grid: SpatialCubeGrid): UnifiedReducedMesh {
  const rawCellCount = grid.getCellCount();
  if (rawCellCount < 3) {
    return {
      positions: new Float32Array(0),
      colors: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
      vertexCount: 0,
      triangleCount: 0,
      rawCellCount,
      removedDuplicates: 0,
      reductionPct: 0,
    };
  }

  const s = grid.getCubeSize();
  const cellMap = new Map<string, SpatialCubeCell>();
  for (const cell of grid.getCells()) {
    cellMap.set(cell.key, cell);
  }

  // Stage 1: Multi-view shell deduplication + isolated ghost pruning
  const cleanCells: SpatialCubeCell[] = [];
  const cleanSet = new Set<string>();
  let removedDuplicates = 0;

  for (const cell of cellMap.values()) {
    let neighborCount = 0;
    let suppressedByStrongerShell = false;
    let maxNormalDiv = 0;

    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          if (dx === 0 && dy === 0 && dz === 0) continue;
          const nb = cellMap.get(`${cell.ix + dx},${cell.iy + dy},${cell.iz + dz}`);
          if (!nb) continue;
          neighborCount++;

          const nDot = cell.nx * nb.nx + cell.ny * nb.ny + cell.nz * nb.nz;
          maxNormalDiv = Math.max(maxNormalDiv, 1 - nDot);

          // Check if neighbor is part of a stronger front/back overlapping wall shell along the same normal
          if (nDot > 0.78) {
            const ddx = nb.x - cell.x;
            const ddy = nb.y - cell.y;
            const ddz = nb.z - cell.z;
            const alongNormal = Math.abs(ddx * nb.nx + ddy * nb.ny + ddz * nb.nz);
            const dist2 = ddx * ddx + ddy * ddy + ddz * ddz;
            const lateral = Math.sqrt(Math.max(0, dist2 - alongNormal * alongNormal));
            if (
              alongNormal > s * 0.55 &&
              alongNormal < s * 2.4 &&
              lateral < s * 1.15 &&
              (nb.viewCount > cell.viewCount || nb.weight > cell.weight * 1.35)
            ) {
              suppressedByStrongerShell = true;
              break;
            }
          }
        }
        if (suppressedByStrongerShell) break;
      }
      if (suppressedByStrongerShell) break;
    }

    if (suppressedByStrongerShell || (cell.viewCount <= 1 && cell.weight < 1.3 && neighborCount < 2)) {
      removedDuplicates++;
      continue;
    }

    cleanCells.push(cell);
    cleanSet.add(cell.key);
  }

  if (cleanCells.length < 3) {
    return {
      positions: new Float32Array(0),
      colors: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
      vertexCount: 0,
      triangleCount: 0,
      rawCellCount,
      removedDuplicates,
      reductionPct: 0,
    };
  }

  // Stage 2: Curvature & Planarity-Aware Adaptive Reduction
  // Smooth planar areas merge into 2x or 3x buckets; corners & structural contours stay at 1x!
  // Compute vertical bounds so plane='Y' is reserved strictly for true horizontal floors/ceilings.
  let minY = Infinity;
  let maxY = -Infinity;
  for (let ci = 0; ci < cleanCells.length; ci++) {
    const cy = cleanCells[ci].y;
    if (cy < minY) minY = cy;
    if (cy > maxY) maxY = cy;
  }

  const planarFactor = cleanCells.length > 28_000 ? 3 : 2;
  const mergedBuckets = new Map<string, MergedVertex>();
  const vertices: MergedVertex[] = [];

  for (let ci = 0; ci < cleanCells.length; ci++) {
    const cell = cleanCells[ci];
    let maxDiv = 0;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          if (dx === 0 && dy === 0 && dz === 0) continue;
          const nb = cellMap.get(`${cell.ix + dx},${cell.iy + dy},${cell.iz + dz}`);
          if (!nb || !cleanSet.has(nb.key)) continue;
          const dot = cell.nx * nb.nx + cell.ny * nb.ny + cell.nz * nb.nz;
          if (1 - dot > maxDiv) maxDiv = 1 - dot;
        }
      }
    }

    const isFeature = cell.edgeScore >= 0.35 || maxDiv > 0.055;
    const stepFactor = isFeature ? 1 : planarFactor;

    const ax = Math.abs(cell.nx);
    const ay = Math.abs(cell.ny);
    const az = Math.abs(cell.nz);
    const isTrueHorizontal =
      ay >= 0.82 &&
      ((cell.ny > 0 && cell.y <= minY + 0.35) ||
        (cell.ny < 0 && cell.y >= maxY - 0.35));

    let plane: 'X' | 'Y' | 'Z' = 'Z';
    let iu = cell.ix;
    let iv = cell.iy;
    let id = cell.iz;
    if (isTrueHorizontal) {
      plane = 'Y';
      iu = cell.ix;
      iv = cell.iz;
      id = cell.iy;
    } else if (ax >= az) {
      plane = 'X';
      iu = cell.iz;
      iv = cell.iy;
      id = cell.ix;
    }

    const bu = Math.round(iu / stepFactor) * stepFactor;
    const bv = Math.round(iv / stepFactor) * stepFactor;
    const bd = Math.round(id / Math.max(1, Math.min(2, stepFactor)));
    const bucketKey = `${plane}:${bu},${bv},${bd}`;

    const existing = mergedBuckets.get(bucketKey);
    const w = Math.max(0.25, cell.weight);
    if (existing) {
      const tw = existing.weight + w;
      const inv = 1 / tw;
      existing.x = (existing.x * existing.weight + cell.x * w) * inv;
      existing.y = (existing.y * existing.weight + cell.y * w) * inv;
      existing.z = (existing.z * existing.weight + cell.z * w) * inv;
      existing.r = (existing.r * existing.weight + cell.r * w) * inv;
      existing.g = (existing.g * existing.weight + cell.g * w) * inv;
      existing.b = (existing.b * existing.weight + cell.b * w) * inv;
      const nnx = existing.nx * existing.weight + cell.nx * w;
      const nny = existing.ny * existing.weight + cell.ny * w;
      const nnz = existing.nz * existing.weight + cell.nz * w;
      const nLen = Math.hypot(nnx, nny, nnz) || 1;
      existing.nx = nnx / nLen;
      existing.ny = nny / nLen;
      existing.nz = nnz / nLen;
      existing.weight = tw;
      if (isFeature) existing.isFeature = true;
    } else {
      const v: MergedVertex = {
        index: vertices.length,
        x: cell.x,
        y: cell.y,
        z: cell.z,
        r: cell.r,
        g: cell.g,
        b: cell.b,
        nx: cell.nx,
        ny: cell.ny,
        nz: cell.nz,
        weight: w,
        isFeature,
        plane,
        iu: bu,
        iv: bv,
        id: bd,
        stepFactor,
      };
      mergedBuckets.set(bucketKey, v);
      vertices.push(v);
    }
  }

  // Stage 3: Build spatial hash for fast connected corner welding & tri-planar quad stitching
  const spatialHash = new Map<string, MergedVertex[]>();
  const hashStep = s * planarFactor;
  for (let i = 0; i < vertices.length; i++) {
    const v = vertices[i];
    const hx = Math.round(v.x / hashStep);
    const hy = Math.round(v.y / hashStep);
    const hz = Math.round(v.z / hashStep);
    const hKey = `${hx},${hy},${hz}`;
    let list = spatialHash.get(hKey);
    if (!list) {
      list = [];
      spatialHash.set(hKey, list);
    }
    list.push(v);
  }

  const findNearestConnected = (
    ref: MergedVertex,
    targetU: number,
    targetV: number,
    maxDist: number
  ): MergedVertex | null => {
    const plane = ref.plane;
    // Try direct planar bucket lookup across stepFactor and adjacent depth slabs first
    for (const stepTry of [1, planarFactor]) {
      const qU = Math.round(targetU / stepTry) * stepTry;
      const qV = Math.round(targetV / stepTry) * stepTry;
      for (let dd = -2; dd <= 2; dd++) {
        const cand = mergedBuckets.get(`${plane}:${qU},${qV},${ref.id + dd}`);
        if (!cand || cand.index === ref.index) continue;
        const d = Math.hypot(cand.x - ref.x, cand.y - ref.y, cand.z - ref.z);
        if (d <= maxDist) return cand;
      }
    }
    return null;
  };

  const triSet = new Set<string>();
  const indicesList: number[] = [];

  const tryAddTriangle = (a: MergedVertex, b: MergedVertex, c: MergedVertex, maxEdge: number) => {
    if (a.index === b.index || b.index === c.index || a.index === c.index) return;

    const abx = b.x - a.x;
    const aby = b.y - a.y;
    const abz = b.z - a.z;
    const acx = c.x - a.x;
    const acy = c.y - a.y;
    const acz = c.z - a.z;
    const bcx = c.x - b.x;
    const bcy = c.y - b.y;
    const bcz = c.z - b.z;

    const eAB2 = abx * abx + aby * aby + abz * abz;
    const eAC2 = acx * acx + acy * acy + acz * acz;
    const eBC2 = bcx * bcx + bcy * bcy + bcz * bcz;
    const maxE2 = maxEdge * maxEdge;
    if (eAB2 > maxE2 || eAC2 > maxE2 || eBC2 > maxE2 || eAB2 < 1e-8 || eAC2 < 1e-8 || eBC2 < 1e-8) {
      return;
    }

    // Reject ultra-thin degenerate sliver triangles
    const cx = aby * acz - abz * acy;
    const cy = abz * acx - abx * acz;
    const cz = abx * acy - aby * acx;
    const area2 = Math.hypot(cx, cy, cz);
    if (area2 < s * s * 0.08) return;

    // Reject triangles oriented nearly perpendicular to their vertex surface normals
    // (prevents fake horizontal shelves/fins from forming on vertical walls)
    const avgNx = a.nx + b.nx + c.nx;
    const avgNy = a.ny + b.ny + c.ny;
    const avgNz = a.nz + b.nz + c.nz;
    const avgNLen = Math.hypot(avgNx, avgNy, avgNz);
    if (avgNLen < 1e-4) return;
    const normalDot = (cx * avgNx + cy * avgNy + cz * avgNz) / (area2 * avgNLen);
    if (Math.abs(normalDot) < 0.52) return;

    // Canonical duplicate-triangle prevention
    let i0 = a.index;
    let i1 = b.index;
    let i2 = c.index;
    let s0 = i0;
    let s1 = i1;
    let s2 = i2;
    if (s0 > s1) [s0, s1] = [s1, s0];
    if (s1 > s2) [s1, s2] = [s2, s1];
    if (s0 > s1) [s0, s1] = [s1, s0];
    const tKey = `${s0},${s1},${s2}`;
    if (triSet.has(tKey)) return;
    triSet.add(tKey);

    // Orient triangle normal consistently with average surfel normal
    if (normalDot < 0) {
      indicesList.push(i0, i2, i1);
    } else {
      indicesList.push(i0, i1, i2);
    }
  };

  // Stitch planar surface patches
  for (let i = 0; i < vertices.length; i++) {
    const a = vertices[i];
    const step = a.stepFactor;
    const maxSearch = s * planarFactor * 2.55;

    const right = findNearestConnected(a, a.iu + step, a.iv, maxSearch);
    const up = findNearestConnected(a, a.iu, a.iv + step, maxSearch);
    const diag = findNearestConnected(a, a.iu + step, a.iv + step, maxSearch * 1.4);

    if (right && up && diag) {
      tryAddTriangle(a, right, diag, maxSearch * 1.35);
      tryAddTriangle(a, diag, up, maxSearch * 1.35);
    } else if (right && up) {
      tryAddTriangle(a, right, up, maxSearch * 1.35);
    } else if (right && diag) {
      tryAddTriangle(a, right, diag, maxSearch * 1.35);
    } else if (up && diag) {
      tryAddTriangle(a, diag, up, maxSearch * 1.35);
    }
  }

  // Stage 4: Bridge orthogonal vertical wall corners (connect X-wall <-> Z-wall into ONE OBJ!)
  // Restrict bridging to vertical walls so horizontal shelves never stitch onto wall surfaces.
  const bridgeDist = s * planarFactor * 2.6;
  const bridgeDist2 = bridgeDist * bridgeDist;
  for (let i = 0; i < vertices.length; i++) {
    const a = vertices[i];
    if (a.plane === 'Y') continue;
    const hx = Math.round(a.x / hashStep);
    const hy = Math.round(a.y / hashStep);
    const hz = Math.round(a.z / hashStep);

    let bestCross1: MergedVertex | null = null;
    let bestCross2: MergedVertex | null = null;
    let d1Best = bridgeDist2;
    let d2Best = bridgeDist2;

    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const list = spatialHash.get(`${hx + dx},${hy + dy},${hz + dz}`);
          if (!list) continue;
          for (let j = 0; j < list.length; j++) {
            const cand = list[j];
            if (cand.index === a.index || cand.plane === a.plane || cand.plane === 'Y') continue;
            const d2 =
              (cand.x - a.x) ** 2 + (cand.y - a.y) ** 2 + (cand.z - a.z) ** 2;
            if (d2 < d1Best) {
              d2Best = d1Best;
              bestCross2 = bestCross1;
              d1Best = d2;
              bestCross1 = cand;
            } else if (d2 < d2Best) {
              d2Best = d2;
              bestCross2 = cand;
            }
          }
        }
      }
    }

    if (bestCross1 && bestCross2) {
      tryAddTriangle(a, bestCross1, bestCross2, bridgeDist * 1.25);
    }
  }

  const vertexCount = vertices.length;
  const positions = new Float32Array(vertexCount * 3);
  const colors = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);

  for (let i = 0; i < vertexCount; i++) {
    const v = vertices[i];
    const i3 = i * 3;
    positions[i3] = v.x;
    positions[i3 + 1] = v.y;
    positions[i3 + 2] = v.z;
    colors[i3] = v.r;
    colors[i3 + 1] = v.g;
    colors[i3 + 2] = v.b;
    normals[i3] = v.nx;
    normals[i3 + 1] = v.ny;
    normals[i3 + 2] = v.nz;
  }

  const indices = new Uint32Array(indicesList);
  const triangleCount = Math.floor(indices.length / 3);
  const naiveRawTris = rawCellCount * 2;
  const reductionPct =
    naiveRawTris > 0
      ? Math.max(0, Math.min(96, Math.round((1 - triangleCount / naiveRawTris) * 100)))
      : 0;

  return {
    positions,
    colors,
    normals,
    indices,
    vertexCount,
    triangleCount,
    rawCellCount,
    removedDuplicates,
    reductionPct,
  };
}
