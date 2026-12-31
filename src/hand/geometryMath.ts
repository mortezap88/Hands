/**
 * Volume II Chapter 1.1: C² Differential Continuity Math & Mesh Fairing
 * Pure, DOM / Three.js-free mathematical primitives eliminating C⁰/C¹
 * discontinuities and retinal Mach-band artifacts:
 *  - Quintic C² smootherstep S₂(t) = 6t⁵ - 15t⁴ + 10t³ (zero 1st & 2nd derivatives at endpoints)
 *  - Cubic C² polynomial smooth min / max (smin2 / smax2)
 *  - Taubin λ|μ volume-preserving mesh fairing with per-vertex stiffness mask
 *  - Post-deformation area-weighted smooth vertex normal recomputation
 *  - Cubic Catmull–Rom 2D meander spline evaluator (for organic veins)
 */

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Quintic C² smootherstep: zero first AND second derivatives at edge0 & edge1.
 * Guarantees continuous principal curvature (no GGX specular tearing or Mach bands!).
 */
export function smootherstep(edge0: number, edge1: number, x: number): number {
  if (edge1 === edge0) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * t * (t * (t * 6 - 15) + 10);
}

/** Exact first derivative of S₂(t) wrt t in [0, 1]. */
export function smootherstepD1(t: number): number {
  const c = clamp(t, 0, 1);
  return 30 * c * c * (c - 1) * (c - 1);
}

/** Exact second derivative of S₂(t) wrt t in [0, 1]. */
export function smootherstepD2(t: number): number {
  const c = clamp(t, 0, 1);
  return 60 * c * (c - 1) * (2 * c - 1);
}

/**
 * Cubic C² polynomial smooth minimum (Inigo Quilez cubic smin):
 * Continuous in value, gradient (C¹), AND curvature/Hessian (C²)!
 */
export function smin2(a: number, b: number, k: number): number {
  if (k <= 1e-6) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0.0) / k;
  return Math.min(a, b) - h * h * h * k * (1.0 / 6.0);
}

/** Cubic C² polynomial smooth maximum. */
export function smax2(a: number, b: number, k: number): number {
  return -smin2(-a, -b, k);
}

/**
 * Compute vertex adjacency CSR lists from an indexed triangle mesh.
 */
export function buildVertexAdjacency(
  vertexCount: number,
  indices: Uint32Array | number[],
): { offsets: Int32Array; neighbors: Int32Array } {
  const sets: Set<number>[] = new Array(vertexCount);
  for (let i = 0; i < vertexCount; i++) sets[i] = new Set<number>();

  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    sets[a].add(b);
    sets[a].add(c);
    sets[b].add(a);
    sets[b].add(c);
    sets[c].add(a);
    sets[c].add(b);
  }

  const offsets = new Int32Array(vertexCount + 1);
  let total = 0;
  for (let i = 0; i < vertexCount; i++) {
    offsets[i] = total;
    total += sets[i].size;
  }
  offsets[vertexCount] = total;

  const neighbors = new Int32Array(total);
  let cursor = 0;
  for (let i = 0; i < vertexCount; i++) {
    for (const nb of sets[i]) {
      neighbors[cursor++] = nb;
    }
  }
  return { offsets, neighbors };
}

/**
 * Taubin λ|μ volume-preserving Laplacian fairing (Taubin 1995):
 * Low-pass filters high-frequency quantization/seam/Mach ripples WITHOUT shrinking
 * cylindrical fingers or hand volume!
 *   lambda = 0.50 (positive shrink step)
 *   mu     = -0.53 (negative inflate recovery step, |mu| > lambda)
 * `weights` (optional per-vertex [0..1]): use 0.25 around sharp nail beds / creases.
 */
export function taubinFairMesh(
  positions: Float32Array,
  indices: Uint32Array | number[],
  iterations = 3,
  lambda = 0.50,
  mu = -0.53,
  weights?: Float32Array,
): void {
  const vertexCount = positions.length / 3;
  const { offsets, neighbors } = buildVertexAdjacency(vertexCount, indices);
  const delta = new Float32Array(positions.length);

  const applyPass = (scale: number) => {
    for (let i = 0; i < vertexCount; i++) {
      const start = offsets[i];
      const end = offsets[i + 1];
      const deg = end - start;
      const i3 = i * 3;
      if (deg === 0) {
        delta[i3] = 0;
        delta[i3 + 1] = 0;
        delta[i3 + 2] = 0;
        continue;
      }
      let sx = 0;
      let sy = 0;
      let sz = 0;
      for (let e = start; e < end; e++) {
        const nb3 = neighbors[e] * 3;
        sx += positions[nb3];
        sy += positions[nb3 + 1];
        sz += positions[nb3 + 2];
      }
      const invDeg = 1.0 / deg;
      const w = weights ? weights[i] : 1.0;
      delta[i3] = (sx * invDeg - positions[i3]) * scale * w;
      delta[i3 + 1] = (sy * invDeg - positions[i3 + 1]) * scale * w;
      delta[i3 + 2] = (sz * invDeg - positions[i3 + 2]) * scale * w;
    }
    for (let k = 0; k < positions.length; k++) {
      positions[k] += delta[k];
    }
  };

  for (let it = 0; it < iterations; it++) {
    applyPass(lambda);
    applyPass(mu);
  }
}

/**
 * Signed closed-mesh volume (divergence theorem) for verifying volume preservation
 * under Taubin fairing and DQS skinning.
 */
export function computeSignedMeshVolume(
  positions: Float32Array,
  indices: Uint32Array | number[],
): number {
  let vol = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const i0 = indices[t] * 3;
    const i1 = indices[t + 1] * 3;
    const i2 = indices[t + 2] * 3;
    const x0 = positions[i0], y0 = positions[i0 + 1], z0 = positions[i0 + 2];
    const x1 = positions[i1], y1 = positions[i1 + 1], z1 = positions[i1 + 2];
    const x2 = positions[i2], y2 = positions[i2 + 1], z2 = positions[i2 + 2];
    vol +=
      x0 * (y1 * z2 - y2 * z1) -
      y0 * (x1 * z2 - x2 * z1) +
      z0 * (x1 * y2 - x2 * y1);
  }
  return Math.abs(vol) / 6.0;
}

/**
 * Recompute smooth area-weighted vertex normals directly from deformed positions.
 * Accumulates unnormalized triangle cross-products (magnitude = 2 * triangle area)
 * so tiny crease slivers never distort shading normals.
 */
export function recomputeAreaWeightedNormals(
  positions: Float32Array,
  indices: Uint32Array | number[],
  outNormals: Float32Array,
): void {
  outNormals.fill(0);
  const triCount = indices.length;
  for (let t = 0; t < triCount; t += 3) {
    const i0 = indices[t] * 3;
    const i1 = indices[t + 1] * 3;
    const i2 = indices[t + 2] * 3;

    const e1x = positions[i1] - positions[i0];
    const e1y = positions[i1 + 1] - positions[i0 + 1];
    const e1z = positions[i1 + 2] - positions[i0 + 2];
    const e2x = positions[i2] - positions[i0];
    const e2y = positions[i2 + 1] - positions[i0 + 1];
    const e2z = positions[i2 + 2] - positions[i0 + 2];

    const fx = e1y * e2z - e1z * e2y;
    const fy = e1z * e2x - e1x * e2z;
    const fz = e1x * e2y - e1y * e2x;

    outNormals[i0] += fx;
    outNormals[i0 + 1] += fy;
    outNormals[i0 + 2] += fz;
    outNormals[i1] += fx;
    outNormals[i1 + 1] += fy;
    outNormals[i1 + 2] += fz;
    outNormals[i2] += fx;
    outNormals[i2 + 1] += fy;
    outNormals[i2 + 2] += fz;
  }

  for (let i = 0; i < outNormals.length; i += 3) {
    const nx = outNormals[i];
    const ny = outNormals[i + 1];
    const nz = outNormals[i + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-8) {
      const inv = 1.0 / len;
      outNormals[i] = nx * inv;
      outNormals[i + 1] = ny * inv;
      outNormals[i + 2] = nz * inv;
    } else {
      outNormals[i] = 0;
      outNormals[i + 1] = 0;
      outNormals[i + 2] = 1;
    }
  }
}

/**
 * Evaluate a 2D centripetal-like Catmull–Rom spline point between p1 and p2
 * (using phantom endpoints p0 and p3) at parameter t in [0, 1].
 */
export function evalCatmullRom2D(
  p0x: number, p0y: number,
  p1x: number, p1y: number,
  p2x: number, p2y: number,
  p3x: number, p3y: number,
  t: number,
): [number, number] {
  const t2 = t * t;
  const t3 = t2 * t;
  const x =
    0.5 *
    (2 * p1x +
      (-p0x + p2x) * t +
      (2 * p0x - 5 * p1x + 4 * p2x - p3x) * t2 +
      (-p0x + 3 * p1x - 3 * p2x + p3x) * t3);
  const y =
    0.5 *
    (2 * p1y +
      (-p0y + p2y) * t +
      (2 * p0y - 5 * p1y + 4 * p2y - p3y) * t2 +
      (-p0y + 3 * p1y - 3 * p2y + p3y) * t3);
  return [x, y];
}

/**
 * Smooth bump/window over [a, b] with C² quintic ramps of width rampWidth on each end.
 */
export function smoothWindow2(x: number, a: number, b: number, ramp: number): number {
  return smootherstep(a, a + ramp, x) * (1 - smootherstep(b - ramp, b, x));
}
