import type { RoomDimensions, SavedCameraPose } from '../types/scanner';

export interface SpatialCubeCell {
  key: string;
  ix: number;
  iy: number;
  iz: number;
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
  nx: number;
  ny: number;
  nz: number;
  radius: number;
  weight: number;
  viewCount: number;
  edgeScore: number;
  lastKeyframeId: number;
}

/**
 * Unified 3D Surfel Cube Space Entity (COLMAP + AliceVision MVS principles):
 * - Fuses multi-view observations via geometric confidence weighting (cos(θ)/Z²)
 * - Stores perspective surfel radius and surface normals for Spark 2DGS rendering
 * - Supports O(1) 3×3×3 voxel lookup for real-time Point-to-Plane ICP alignment
 * - Runs bilateral surfel-normal smoothing to flatten walls while preserving sharp 90° edges
 */
export class SpatialCubeGrid {
  private cells = new Map<string, SpatialCubeCell>();
  private cubeSize: number;
  private maxCells: number;

  constructor(cubeSize = 0.04, maxCells = 180_000) {
    this.cubeSize = cubeSize;
    this.maxCells = maxCells;
  }

  setCubeSize(nextSize: number): void {
    this.cubeSize = Math.max(0.025, Math.min(0.22, nextSize));
  }

  getCubeSize(): number {
    return this.cubeSize;
  }

  getCellCount(): number {
    return this.cells.size;
  }

  getCells(): IterableIterator<SpatialCubeCell> {
    return this.cells.values();
  }

  clear(): void {
    this.cells.clear();
  }

  /**
   * O(1) 3×3×3 neighborhood hash lookup for real-time Point-to-Plane ICP registration.
   */
  findNearestCell(x: number, y: number, z: number, maxDist: number): SpatialCubeCell | null {
    const s = this.cubeSize;
    const cx = Math.round(x / s);
    const cy = Math.round(y / s);
    const cz = Math.round(z / s);
    const maxDist2 = maxDist * maxDist;

    let best: SpatialCubeCell | null = null;
    let bestD2 = maxDist2;

    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const cell = this.cells.get(`${cx + dx},${cy + dy},${cz + dz}`);
          if (!cell) continue;
          const ddx = cell.x - x;
          const ddy = cell.y - y;
          const ddz = cell.z - z;
          const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (d2 < bestD2) {
            bestD2 = d2;
            best = cell;
          }
        }
      }
    }
    return best;
  }

  fusePoint(
    x: number,
    y: number,
    z: number,
    r: number,
    g: number,
    b: number,
    isContour: boolean,
    keyframeId: number,
    nx = 0,
    ny = 0,
    nz = 1,
    confidence = 1,
    surfelRadius = 0.032
  ): void {
    const s = this.cubeSize;
    const ix = Math.round(x / s);
    const iy = Math.round(y / s);
    const iz = Math.round(z / s);
    const key = `${ix},${iy},${iz}`;
    const obsW = Math.max(0.15, Math.min(4.0, confidence));
    const nLenIn = Math.hypot(nx, ny, nz) || 1;
    const nnxIn = nx / nLenIn;
    const nnyIn = ny / nLenIn;
    const nnzIn = nz / nLenIn;

    let target = this.cells.get(key);

    // If exact voxel is empty, check adjacent voxels along the same surface plane so
    // slight depth jitter fuses onto the ONE true wall plane instead of creating parallel shells.
    if (!target) {
      const maxNormalDist = s * 1.35;
      const maxLateralDist2 = (s * 0.92) * (s * 0.92);
      let bestScore = Infinity;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            if (dx === 0 && dy === 0 && dz === 0) continue;
            const nb = this.cells.get(`${ix + dx},${iy + dy},${iz + dz}`);
            if (!nb) continue;
            const nDot = nb.nx * nnxIn + nb.ny * nnyIn + nb.nz * nnzIn;
            if (nDot < 0.80) continue;

            const ddx = x - nb.x;
            const ddy = y - nb.y;
            const ddz = z - nb.z;
            const alongNormal = Math.abs(ddx * nb.nx + ddy * nb.ny + ddz * nb.nz);
            if (alongNormal > maxNormalDist) continue;
            const dist2 = ddx * ddx + ddy * ddy + ddz * ddz;
            const lateral2 = Math.max(0, dist2 - alongNormal * alongNormal);
            if (lateral2 <= maxLateralDist2 && dist2 < bestScore) {
              bestScore = dist2;
              target = nb;
            }
          }
        }
      }
    }

    if (target) {
      const w = target.weight;
      // Reject severe normal inversion outliers from grazing artifacts
      const nDot = target.nx * nnxIn + target.ny * nnyIn + target.nz * nnzIn;
      if (target.viewCount >= 2 && nDot < -0.25) {
        return;
      }

      const colorDist = Math.hypot(r - target.r, g - target.g, b - target.b);
      const colorTrust = target.viewCount >= 2 && colorDist > 0.35 ? 0.2 : 1.0;
      const effW = obsW * colorTrust;

      const totalW = w + effW;
      const inv = 1 / totalW;
      target.x = (target.x * w + x * effW) * inv;
      target.y = (target.y * w + y * effW) * inv;
      target.z = (target.z * w + z * effW) * inv;
      target.r = (target.r * w + r * effW) * inv;
      target.g = (target.g * w + g * effW) * inv;
      target.b = (target.b * w + b * effW) * inv;
      target.radius = (target.radius * w + surfelRadius * effW) * inv;

      const nnx = (target.nx * w + nnxIn * effW) * inv;
      const nny = (target.ny * w + nnyIn * effW) * inv;
      const nnz = (target.nz * w + nnzIn * effW) * inv;
      const nLen = Math.hypot(nnx, nny, nnz) || 1;
      target.nx = nnx / nLen;
      target.ny = nny / nLen;
      target.nz = nnz / nLen;

      target.weight = Math.min(36, totalW);
      if (target.lastKeyframeId !== keyframeId) {
        target.viewCount = Math.min(64, target.viewCount + 1);
      }
      if (isContour) {
        target.edgeScore = Math.min(1, target.edgeScore + 0.55);
      } else {
        target.edgeScore *= 0.92;
      }
      target.lastKeyframeId = keyframeId;
      return;
    }

    if (this.cells.size >= this.maxCells) return;

    this.cells.set(key, {
      key,
      ix,
      iy,
      iz,
      x,
      y,
      z,
      r,
      g,
      b,
      nx: nnxIn,
      ny: nnyIn,
      nz: nnzIn,
      radius: surfelRadius,
      weight: obsW,
      viewCount: 1,
      edgeScore: isContour ? 1 : 0,
      lastKeyframeId: keyframeId,
    });
  }

  /**
   * AliceVision / COLMAP Surfel Refinement:
   * Bilateral normal & position smoothing across adjacent agreeing cells so walls,
   * floors, and furniture look cleanly surfaced rather than jittered noise.
   */
  refineSurfelsAndNormals(smoothPositions = true): void {
    const updates = new Map<
      string,
      { nx: number; ny: number; nz: number; x: number; y: number; z: number }
    >();

    for (const [key, cell] of this.cells) {
      let sumNx = cell.nx * 2.0;
      let sumNy = cell.ny * 2.0;
      let sumNz = cell.nz * 2.0;
      let sumX = cell.x * 2.0;
      let sumY = cell.y * 2.0;
      let sumZ = cell.z * 2.0;
      let wSum = 2.0;

      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            if (dx === 0 && dy === 0 && dz === 0) continue;
            const nb = this.cells.get(`${cell.ix + dx},${cell.iy + dy},${cell.iz + dz}`);
            if (!nb) continue;
            const nDot = cell.nx * nb.nx + cell.ny * nb.ny + cell.nz * nb.nz;
            if (nDot < 0.68) continue; // Preserve sharp corners & creases!
            const colDist = Math.hypot(cell.r - nb.r, cell.g - nb.g, cell.b - nb.b);
            if (colDist > 0.3) continue;

            const w = nDot * Math.min(2.5, nb.weight * 0.5);
            sumNx += nb.nx * w;
            sumNy += nb.ny * w;
            sumNz += nb.nz * w;
            if (smoothPositions) {
              sumX += nb.x * w * 0.35;
              sumY += nb.y * w * 0.35;
              sumZ += nb.z * w * 0.35;
              wSum += w * 0.35;
            }
          }
        }
      }

      const nLen = Math.hypot(sumNx, sumNy, sumNz) || 1;
      updates.set(key, {
        nx: sumNx / nLen,
        ny: sumNy / nLen,
        nz: sumNz / nLen,
        x: smoothPositions ? (cell.x * 1.4 + sumX / Math.max(1, wSum)) / 2.4 : cell.x,
        y: smoothPositions ? (cell.y * 1.4 + sumY / Math.max(1, wSum)) / 2.4 : cell.y,
        z: smoothPositions ? (cell.z * 1.4 + sumZ / Math.max(1, wSum)) / 2.4 : cell.z,
      });
    }

    for (const [key, u] of updates) {
      const cell = this.cells.get(key);
      if (!cell) continue;
      cell.nx = u.nx;
      cell.ny = u.ny;
      cell.nz = u.nz;
      if (smoothPositions) {
        cell.x = u.x;
        cell.y = u.y;
        cell.z = u.z;
      }
    }
  }

  eraseWithinSphere(cx: number, cy: number, cz: number, radius: number): number {
    const r2 = radius * radius;
    let removed = 0;
    for (const [key, cell] of this.cells) {
      const dx = cell.x - cx;
      const dy = cell.y - cy;
      const dz = cell.z - cz;
      if (dx * dx + dy * dy + dz * dz <= r2) {
        this.cells.delete(key);
        removed++;
      }
    }
    return removed;
  }

  /**
   * Removes isolated single-hit transient cells that lack nearby neighbors.
   */
  pruneStrayNoise(currentKfId = 0, minAge = 0): number {
    let removed = 0;
    for (const [key, cell] of this.cells) {
      if (cell.viewCount > 1 || cell.weight > 1.4 || cell.edgeScore >= 0.5) continue;
      if (minAge > 0 && currentKfId - cell.lastKeyframeId < minAge) continue;

      let neighborCount = 0;
      for (let dx = -1; dx <= 1 && neighborCount < 2; dx++) {
        for (let dy = -1; dy <= 1 && neighborCount < 2; dy++) {
          for (let dz = -1; dz <= 1 && neighborCount < 2; dz++) {
            if (dx === 0 && dy === 0 && dz === 0) continue;
            if (this.cells.has(`${cell.ix + dx},${cell.iy + dy},${cell.iz + dz}`)) {
              neighborCount++;
            }
          }
        }
      }

      if (neighborCount < 2) {
        this.cells.delete(key);
        removed++;
      }
    }
    return removed;
  }

  removeByKeyframeId(keyframeId: number): number {
    let removed = 0;
    for (const [key, cell] of this.cells) {
      if (cell.lastKeyframeId === keyframeId && cell.viewCount <= 1) {
        this.cells.delete(key);
        removed++;
      }
    }
    return removed;
  }

  writeBuffers(
    positions: Float32Array,
    colors: Float32Array,
    contourPositions: Float32Array,
    maxPoints: number,
    maxContourPoints: number
  ): { pointCount: number; contourCount: number; dimensions: RoomDimensions | null } {
    let pointCount = 0;
    let contourCount = 0;

    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    for (const cell of this.cells.values()) {
      if (cell.x < minX) minX = cell.x;
      if (cell.y < minY) minY = cell.y;
      if (cell.z < minZ) minZ = cell.z;
      if (cell.x > maxX) maxX = cell.x;
      if (cell.y > maxY) maxY = cell.y;
      if (cell.z > maxZ) maxZ = cell.z;

      if (pointCount < maxPoints) {
        const i3 = pointCount * 3;
        positions[i3] = cell.x;
        positions[i3 + 1] = cell.y;
        positions[i3 + 2] = cell.z;
        colors[i3] = cell.r;
        colors[i3 + 1] = cell.g;
        colors[i3 + 2] = cell.b;
        pointCount++;
      }

      if (cell.edgeScore >= 0.45 && contourCount < maxContourPoints) {
        const c3 = contourCount * 3;
        contourPositions[c3] = cell.x;
        contourPositions[c3 + 1] = cell.y;
        contourPositions[c3 + 2] = cell.z;
        contourCount++;
      }
    }

    const dimensions: RoomDimensions | null =
      pointCount > 10
        ? {
            width: Math.max(0.1, maxX - minX),
            height: Math.max(0.1, maxY - minY),
            depth: Math.max(0.1, maxZ - minZ),
            minX,
            minY,
            minZ,
            maxX,
            maxY,
            maxZ,
            cubeCount: this.cells.size,
            contourCount,
          }
        : null;

    return { pointCount, contourCount, dimensions };
  }

  exportJSON(cameraPath: SavedCameraPose[]): Blob {
    const cellsArray = Array.from(this.cells.values()).map((c) => ({
      i: [c.ix, c.iy, c.iz],
      p: [Number(c.x.toFixed(4)), Number(c.y.toFixed(4)), Number(c.z.toFixed(4))],
      n: [Number(c.nx.toFixed(3)), Number(c.ny.toFixed(3)), Number(c.nz.toFixed(3))],
      rgb: [Math.round(c.r * 255), Math.round(c.g * 255), Math.round(c.b * 255)],
      r: Number(c.radius.toFixed(4)),
      w: Number(c.weight.toFixed(2)),
      views: c.viewCount,
      edge: Number(c.edgeScore.toFixed(2)),
    }));

    const payload = {
      format: 'depthfield-neural-mvs-v2',
      cubeSizeMeters: this.cubeSize,
      totalCells: cellsArray.length,
      cameraTrajectory: cameraPath,
      cells: cellsArray,
    };

    return new Blob([JSON.stringify(payload)], { type: 'application/json' });
  }
}
