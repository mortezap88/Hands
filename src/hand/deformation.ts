/**
 * Volume II Chapters 3 & 4: Unified 7-Step Pure Deformation & Contact Pipeline
 * Zero DOM / Three.js dependencies so rigid-segment skinning, antipodal DQS volume
 * preservation, PSD knuckle peaks, Signorini–KKT contact flattening, V_cap cheek
 * bulging, and post-contact area-weighted normals are 100% unit-testable!
 *
 * Strict execution order (Ch 4.3):
 *   [1] Base C² geometry (built & Taubin-faired in anatomy.ts)
 *   [2] Quaternion FK + DLS Contact IK (kinematics.ts)
 *   [3] Pre-skin rest-space PSD correctives (MCP peaks, PIP/DIP diamond plateaus,
 *       palmar crease tuck + lateral J=1 pillow bulge, EDC tension flattening)
 *   [4] Antipodal-safe Hybrid DQS / LBS skinning
 *   [5] 2–3× Gauss–Seidel Contact Passes + V_cap annular cheek bulge
 *   [6] Prony viscoelastic easing (τ_fast = 0.06 s, τ_slow = 0.35 s)
 *   [7] Post-contact area-weighted smooth normals + aContact=[contactPressure, contactAO]
 */

import {
  BONE_COUNT,
  BONE_DEFS,
  BONE_INDEX_BY_ID,
  FINGER_SPECS,
  type FingerName,
  type HandMeshData,
  type Vec3,
} from './anatomy';
import { clamp, smootherstep, recomputeAreaWeightedNormals } from './geometryMath';
import {
  computeWorldBoneFrames,
  quatRotateVec,
  type HandPoseMap,
  type Quat,
  type WorldBoneFrame,
} from './kinematics';

const DEG = Math.PI / 180;

export interface ContactBuffers {
  /** Per-vertex contact attributes [contactPressure, contactAO] packed vec2. */
  contactAttr: Float32Array;
  /** Deformed world/object positions (updated in place). */
  positions: Float32Array;
  /** Post-contact area-weighted smooth vertex normals (updated in place). */
  normals: Float32Array;
}

export interface DeformStats {
  activeContactVerts: number;
  maxPenetrationCm: number;
  maxBulgeCm: number;
}

export interface ContactSphereProxy {
  finger: FingerName | 'palm';
  cx: number;
  cy: number;
  cz: number;
  radius: number;
}

export interface BoneDualQuat {
  rx: number; ry: number; rz: number; rw: number; // real part (rotation quat)
  dx: number; dy: number; dz: number; dw: number; // dual part (0.5 * t * r)
  tx: number; ty: number; tz: number; // exact LBS translation t = pos - q * head
}

/** Build exact rigid skinning dual quaternions mapping rest-space -> world-space. */
export function buildBoneDualQuats(frames: WorldBoneFrame[]): BoneDualQuat[] {
  const out: BoneDualQuat[] = new Array(BONE_COUNT);
  for (let i = 0; i < BONE_COUNT; i++) {
    const def = BONE_DEFS[i];
    const f = frames[i];
    const q = f.quat;
    const rh = quatRotateVec(q, def.head);
    const tx = f.pos.x - rh.x;
    const ty = f.pos.y - rh.y;
    const tz = f.pos.z - rh.z;

    // d = 0.5 * (tx, ty, tz, 0) * (qx, qy, qz, qw)
    const dx = 0.5 * (tx * q.w + ty * q.z - tz * q.y);
    const dy = 0.5 * (-tx * q.z + ty * q.w + tz * q.x);
    const dz = 0.5 * (tx * q.y - ty * q.x + tz * q.w);
    const dw = 0.5 * (-tx * q.x - ty * q.y - tz * q.z);

    out[i] = { rx: q.x, ry: q.y, rz: q.z, rw: q.w, dx, dy, dz, dw, tx, ty, tz };
  }
  return out;
}

/** Exact Hertzian contact radius a = sqrt(R* * delta). */
export function computeHertzPatchRadius(effectiveR: number, delta: number): number {
  return Math.sqrt(Math.max(0, effectiveR) * Math.max(0, delta));
}

/** Exact displaced spherical-cap volume V_cap = (pi * delta^2 / 3) * (3R - delta). */
export function computeSphericalCapVolume(radius: number, delta: number): number {
  const d = Math.max(0, Math.min(radius, delta));
  return (Math.PI * d * d / 3.0) * (3.0 * radius - d);
}

/**
 * Vol II Ch 4.1 & 4.2: Pure single-pair Signorini–KKT contact resolver with
 * septum-lock ceiling, Hertzian disc flattening, V_cap annular cheek bulge,
 * nail rigidity protection, and contactPressure / contactAO outputs.
 */
export function resolveContactSphereVertex(
  vx: number, vy: number, vz: number,
  nx: number, ny: number, nz: number,
  px: number, py: number, pz: number,
  proxyRadius: number,
  effectiveR: number,
  kRatioSelf: number,
  maxDepthCm: number,
  nailRigidMask: number,
  outDisp: [number, number, number],
): { penetration: number; bulge: number; pressure: number; ao: number } {
  const rx = vx - px;
  const ry = vy - py;
  const rz = vz - pz;
  const dist = Math.hypot(rx, ry, rz);

  // Soft Hertzian annulus extends to a + 1.6a around contact patch
  const rawPen = proxyRadius - dist;
  const rigidityGuard = 1.0 - clamp(nailRigidMask, 0, 1);

  if (rawPen > 0 && dist > 1e-6) {
    // Smooth C∞ tanh septum-lock ceiling + soft quintic onset near rawPen=0 (zero hard C⁰ flat facets!)
    const onset = smootherstep(0.0, 0.055, rawPen);
    const rawDelta = rawPen * kRatioSelf;
    const delta = maxDepthCm * Math.tanh(rawDelta / Math.max(0.05, maxDepthCm)) * onset * rigidityGuard;
    const invD = 1.0 / dist;
    const dx = rx * invD;
    const dy = ry * invD;
    const dz = rz * invD;
    outDisp[0] += dx * delta;
    outDisp[1] += dy * delta;
    outDisp[2] += dz * delta;

    const pressure = clamp((delta / Math.max(0.06, maxDepthCm * 0.72)), 0, 1);
    const ao = clamp((0.35 + 0.65 * pressure) * onset, 0, 1);
    return { penetration: delta, bulge: 0, pressure, ao };
  }

  // Annular cheek bulge driven by displaced spherical cap volume V_cap with smooth quintic shoulders!
  const shellMargin = proxyRadius * 0.65;
  if (rawPen > -shellMargin && rawPen <= 0) {
    const refDelta = Math.min(maxDepthCm, 0.14) * kRatioSelf;
    const a = Math.max(0.18, computeHertzPatchRadius(effectiveR, refDelta));
    const rRing = -rawPen; // distance outside contact boundary
    if (rRing < a * 1.6) {
      const vCap = computeSphericalCapVolume(effectiveR, refDelta);
      const u = rRing / (a * 1.6);
      const ringEnv = smootherstep(0.0, 0.22, u) * Math.sin(u * Math.PI) * (1.0 - smootherstep(0.62, 1.0, u));
      const amp = Math.min(0.11, (vCap / (Math.PI * Math.max(0.15, a * a) * 2.2)) * 0.45) * rigidityGuard;
      const b = amp * ringEnv;
      outDisp[0] += nx * b;
      outDisp[1] += ny * b;
      outDisp[2] += nz * b;
      const ao = clamp((1.0 - u) * 0.55, 0, 1);
      return { penetration: 0, bulge: b, pressure: 0, ao };
    }
  }

  return { penetration: 0, bulge: 0, pressure: 0, ao: 0 };
}

/**
 * Compute reusable workspace for zero-GC real-time CPU deformation.
 */
export interface HandDeformer {
  restPos: Float32Array;
  restNorm: Float32Array;
  psdPos: Float32Array;
  dqsNormScratch: Float32Array;
  contactPrevPressure: Float32Array;
  contactPrevAO: Float32Array;
  contactTargetPressure: Float32Array;
  contactTargetAO: Float32Array;
  contactFastP: Float32Array;
  contactSlowP: Float32Array;
  /** Which finger (0=thumb..4=pinky, 5=palm/other) owns each vertex. */
  vertFingerId: Int8Array;
  /** Per-vertex joint proximity descriptor for fast Step 3 PSD. */
  jointMask: Uint8Array; // bitmask: 1=mcp, 2=pip, 4=dip, 8=dorsal, 16=palmar
  jointBoneIdx: Uint8Array;
  /** Localized post-deform Taubin smoothing weights strictly inside bending collars (0 on rigid shafts!). */
  collarSmoothWeights: Float32Array;
  collarActiveVerts: Int32Array;
  collarAdjOffsets: Int32Array;
  collarAdjNeighbors: Int32Array;
  collarDeltaScratch: Float32Array;
}

const FINGER_LIST: FingerName[] = ['thumb', 'index', 'middle', 'ring', 'pinky'];
const FINGER_TO_ID: Record<FingerName, number> = {
  thumb: 0,
  index: 1,
  middle: 2,
  ring: 3,
  pinky: 4,
};

export function createHandDeformer(mesh: HandMeshData): HandDeformer {
  const n = mesh.vertexCount;
  const vertFingerId = new Int8Array(n);
  vertFingerId.fill(5);
  const jointMask = new Uint8Array(n);
  const jointBoneIdx = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const owner = mesh.ownerBone[i];
    const def = BONE_DEFS[owner];
    if (def.finger) vertFingerId[i] = FINGER_TO_ID[def.finger];

    const i3 = i * 3;
    const pz = mesh.positions[i3 + 2];
    const nz = mesh.normals[i3 + 2];
    let mask = 0;
    if (nz < -0.18) mask |= 8; // dorsal
    if (nz > 0.18 || mesh.palmarCreaseMask[i] > 0.05) mask |= 16; // palmar

    // Detect proximity to MCP / PIP / DIP knuckles in rest pose for Step 3 PSD
    let bestJDist = 99;
    let bestJType = 0;
    let bestJIdx = owner;
    for (const spec of FINGER_SPECS) {
      if (spec.name === 'thumb') continue;
      for (let j = 0; j < 3; j++) {
        const b = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[j]]];
        const d = Math.hypot(
          mesh.positions[i3] - b.head.x,
          mesh.positions[i3 + 1] - b.head.y,
          pz - b.head.z,
        );
        if (d < 1.35 && d < bestJDist) {
          bestJDist = d;
          bestJType = j === 0 ? 1 : j === 1 ? 2 : 4;
          bestJIdx = b.index;
        }
      }
    }
    if (bestJType > 0) {
      mask |= bestJType;
      jointBoneIdx[i] = bestJIdx;
    }
    jointMask[i] = mask;
  }

  const collarSmoothWeights = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const px = mesh.positions[i3];
    const py = mesh.positions[i3 + 1];
    const pz = mesh.positions[i3 + 2];
    const nailGuard = 1.0 - clamp(mesh.nailRigidMask[i], 0, 1);

    // Bending collar 1: MCP4/MCP5 & outer ulnar hypothenar hinge arch
    const mcp45 =
      smootherstep(-1.0, -2.1, px) *
      smootherstep(5.8, 7.2, py) *
      (1.0 - smootherstep(9.4, 10.6, py));
    // Bending collar 2: Thumb-index web & radial thenar edge down toward wrist
    const thumbWeb =
      smootherstep(1.6, 2.7, px) *
      smootherstep(0.6, 2.1, py) *
      (1.0 - smootherstep(8.6, 9.9, py));
    // Bending collar 3: Upper palm / Heart Line flex strip & interdigital base saddles
    const upperPalm =
      smootherstep(-3.1, -1.8, px) *
      (1.0 - smootherstep(2.0, 3.2, px)) *
      smootherstep(5.4, 6.8, py) *
      (1.0 - smootherstep(9.3, 10.5, py)) *
      smootherstep(-0.2, 0.45, pz);
    // Zero shrinkage on locked rigid shafts (owner weight >= 0.999 above y = 10.2)
    const shaftGuard =
      mesh.skinWeights[i * 4] >= 0.999 && py > 10.1 ? 0.0 : 1.0;

    collarSmoothWeights[i] = Math.max(mcp45 * 0.95, thumbWeb * 0.9, upperPalm * 0.72, mesh.webMask[i] * 0.85) * nailGuard * shaftGuard;
  }

  // Precompute zero-GC CSR adjacency ONLY for active collar vertices (turns 185 ms -> ~0.3 ms/frame!)
  const activeList: number[] = [];
  const isActive = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (collarSmoothWeights[i] > 1e-3) {
      activeList.push(i);
      isActive[i] = 1;
    }
  }
  const adjSets: number[][] = Array.from({ length: n }, () => []);
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const a = mesh.indices[t];
    const b = mesh.indices[t + 1];
    const c = mesh.indices[t + 2];
    if (isActive[a]) {
      if (!adjSets[a].includes(b)) adjSets[a].push(b);
      if (!adjSets[a].includes(c)) adjSets[a].push(c);
    }
    if (isActive[b]) {
      if (!adjSets[b].includes(a)) adjSets[b].push(a);
      if (!adjSets[b].includes(c)) adjSets[b].push(c);
    }
    if (isActive[c]) {
      if (!adjSets[c].includes(a)) adjSets[c].push(a);
      if (!adjSets[c].includes(b)) adjSets[c].push(b);
    }
  }
  const collarActiveVerts = new Int32Array(activeList);
  const collarAdjOffsets = new Int32Array(activeList.length + 1);
  let totalDeg = 0;
  for (let k = 0; k < activeList.length; k++) {
    collarAdjOffsets[k] = totalDeg;
    totalDeg += adjSets[activeList[k]].length;
  }
  collarAdjOffsets[activeList.length] = totalDeg;
  const collarAdjNeighbors = new Int32Array(totalDeg);
  let cursor = 0;
  for (let k = 0; k < activeList.length; k++) {
    const nbs = adjSets[activeList[k]];
    for (let j = 0; j < nbs.length; j++) collarAdjNeighbors[cursor++] = nbs[j];
  }

  return {
    restPos: new Float32Array(mesh.positions),
    restNorm: new Float32Array(mesh.normals),
    psdPos: new Float32Array(mesh.positions.length),
    dqsNormScratch: new Float32Array(mesh.normals.length),
    contactPrevPressure: new Float32Array(n),
    contactPrevAO: new Float32Array(n),
    contactTargetPressure: new Float32Array(n),
    contactTargetAO: new Float32Array(n),
    contactFastP: new Float32Array(n),
    contactSlowP: new Float32Array(n),
    vertFingerId,
    jointMask,
    jointBoneIdx,
    collarSmoothWeights,
    collarActiveVerts,
    collarAdjOffsets,
    collarAdjNeighbors,
    collarDeltaScratch: new Float32Array(activeList.length * 3),
  };
}

/**
 * Execute the full Vol II Ch 3 & Ch 4 unified deformation pipeline!
 * Writes updated `positions`, `normals`, and `contactAttr` ([pressure, ao]).
 */
export function evaluateHandDeformation(
  mesh: HandMeshData,
  deformer: HandDeformer,
  pose: HandPoseMap,
  buffers: ContactBuffers,
  dt = 0.016,
  framesOverride?: WorldBoneFrame[],
): DeformStats {
  const n = mesh.vertexCount;
  const frames = framesOverride ?? computeWorldBoneFrames(pose);
  const bDqs = buildBoneDualQuats(frames);

  const restP = deformer.restPos;
  const restN = deformer.restNorm;
  const psdP = deformer.psdPos;
  const outP = buffers.positions;
  const outN = buffers.normals;
  const outC = buffers.contactAttr;

  // Precompute per-bone PSD flexion activations using quintic S₂ over 25°-95° (MCP) / 25°-105° (PIP/DIP)
  const flexAct = new Float32Array(BONE_COUNT);
  for (let i = 0; i < BONE_COUNT; i++) {
    const def = BONE_DEFS[i];
    const ang = pose[def.id].x;
    if (def.joint === 'mcp') {
      flexAct[i] = smootherstep(25 * DEG, 95 * DEG, ang);
    } else if (def.joint === 'pip' || def.joint === 'dip' || def.joint === 'ip') {
      flexAct[i] = smootherstep(25 * DEG, 105 * DEG, ang);
    }
  }

  // -------------------------------------------------------------------------
  // STEP 3: Pre-Skin Rest-Space Pose-Space Correctives (PSD)
  // -------------------------------------------------------------------------
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let x = restP[i3];
    let y = restP[i3 + 1];
    let z = restP[i3 + 2];
    const nx = restN[i3];
    const ny = restN[i3 + 1];
    const nz = restN[i3 + 2];

    const jm = deformer.jointMask[i];
    if (jm & 7) {
      const jb = deformer.jointBoneIdx[i];
      const act = flexAct[jb];
      if (act > 0.004) {
        const bDef = BONE_DEFS[jb];
        const dx = x - bDef.head.x;
        const dy = y - bDef.head.y;
        const dz = z - bDef.head.z;
        const dAxial = Math.abs(dy);
        const rLocal = Math.hypot(dx, dy, dz);

        const webGuard = 1.0 - clamp(mesh.webMask ? mesh.webMask[i] : 0, 0, 1);
        if ((jm & 1) && (jm & 8)) {
          // 1. Boxy dorsal MCP knuckle peak tapered smoothly to 0.0 toward outer ulnar/radial edges
          //    (prevents spiky jagged folds past the bone rim on MCP4/MCP5!)
          const isPinky = jb === BONE_INDEX_BY_ID.pinky_mcp;
          const isRing = jb === BONE_INDEX_BY_ID.ring_mcp;
          const latWidth = isPinky ? 0.50 : isRing ? 0.60 : 0.74;
          const latTaper = 1.0 - smootherstep(latWidth * 0.25, latWidth * 0.86, Math.abs(dx));
          const outerEdgeTaper = 1.0 - smootherstep(2.40, 3.32, Math.abs(x));
          const axialSigma = isPinky || isRing ? 0.62 : 0.48;
          const kEnv =
            Math.exp(-(dAxial * dAxial) / (2 * axialSigma * axialSigma)) *
            smootherstep(1.32, 0.50, rLocal) *
            latTaper *
            outerEdgeTaper *
            webGuard;
          const dorsalAmt = clamp(-nz, 0, 1);
          const mcpAmp = isPinky ? 0.050 : isRing ? 0.095 : 0.175;
          const peak = mcpAmp * act * kEnv * dorsalAmt;
          x += nx * peak;
          y += ny * peak;
          z += nz * peak;
          // 4. Dorsal EDC tension flattening just proximal to flexed MCP (feathered radially!)
          if (dy < -0.25 && dy > -1.35) {
            const flat = 0.045 * act * smootherstep(-1.35, -0.55, dy) * dorsalAmt * latTaper * outerEdgeTaper;
            z += flat; // pulls softly inward (+Z) flanking peak
          }
        } else if (((jm & 2) || (jm & 4)) && (jm & 8)) {
          // 2. Flat-topped bicondylar PIP/DIP diamond plateau tapered smoothly at lateral rims
          const edgeTaper = 1.0 - smootherstep(0.28, 0.80, Math.abs(dx));
          const pEnv = Math.exp(-(dAxial * dAxial) / (2 * 0.35 * 0.35)) * smootherstep(1.05, 0.35, rLocal) * edgeTaper;
          const dorsalAmt = clamp(-nz, 0, 1);
          const twinBias = Math.min(1, Math.abs(dx) / 0.42);
          const amp = (jm & 2) ? 0.125 : 0.095;
          const plat = amp * act * pEnv * dorsalAmt * (0.72 + 0.36 * twinBias);
          x += nx * plat + Math.sign(dx) * twinBias * 0.032 * act * pEnv;
          y += ny * plat;
          z += nz * plat;
        }

        // 3. Soft-feathered palmar crease tuck (webMask protected so interdigital clefts never pinch!)
        const crease = mesh.palmarCreaseMask[i] * webGuard;
        if (crease > 0.02) {
          const tuck = 0.11 * act * crease * (1.0 - mesh.nailRigidMask[i]);
          z -= tuck * clamp(nz, 0.2, 1.0);
        } else if ((jm & 16) && webGuard > 0.05 && dAxial > 0.22 && dAxial < 0.78 && Math.abs(dx) > 0.35) {
          // Lateral J=1 cheek pillow bulge flanking tucked crease
          const pillowEnv = Math.exp(-Math.pow((dAxial - 0.48) / 0.22, 2)) * smootherstep(0.32, 0.72, Math.abs(dx));
          const bulge = 0.075 * act * pillowEnv * webGuard;
          x += Math.sign(dx) * bulge;
        }
      }
    }

    psdP[i3] = x;
    psdP[i3 + 1] = y;
    psdP[i3 + 2] = z;
  }

  // -------------------------------------------------------------------------
  // STEP 4: Antipodal-Safe Hybrid Dual Quaternion Skinning (DQS) / LBS
  // -------------------------------------------------------------------------
  const sIdx = mesh.skinIndices;
  const sW = mesh.skinWeights;
  const dqsW = mesh.dqsWeight;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const i4 = i * 4;
    const px = psdP[i3];
    const py = psdP[i3 + 1];
    const pz = psdP[i3 + 2];

    const b0 = sIdx[i4];
    const w0 = sW[i4];

    // Fast path: 100% rigid diaphyseal shaft vertex (w0 >= 0.9999)!
    if (w0 >= 0.9999) {
      const f = bDqs[b0];
      const q: Quat = { x: f.rx, y: f.ry, z: f.rz, w: f.rw };
      const rp = quatRotateVec(q, { x: px, y: py, z: pz });
      outP[i3] = rp.x + f.tx;
      outP[i3 + 1] = rp.y + f.ty;
      outP[i3 + 2] = rp.z + f.tz;
      continue;
    }

    // Blended joint / wrist / thenar vertex: pick highest-weight non-zero slot as antipodal anchor!
    let anchorSlot = 0;
    let anchorMaxW = w0;
    for (let s = 1; s < 4; s++) {
      if (sW[i4 + s] > anchorMaxW) {
        anchorMaxW = sW[i4 + s];
        anchorSlot = s;
      }
    }
    const anchor = bDqs[sIdx[i4 + anchorSlot]];
    let rx = 0, ry = 0, rz = 0, rw = 0;
    let dx = 0, dy = 0, dz = 0, dw = 0;
    let lx = 0, ly = 0, lz = 0;

    const blendAlpha = dqsW[i];
    const doLbs = blendAlpha < 0.999;

    for (let slot = 0; slot < 4; slot++) {
      const w = sW[i4 + slot];
      if (w <= 1e-6) continue;
      const bi = sIdx[i4 + slot];
      const dq = bDqs[bi];

      // Antipodal hemisphere check: dot(qAnchor, qJ) < 0 => negate!
      const dotSign =
        anchor.rx * dq.rx + anchor.ry * dq.ry + anchor.rz * dq.rz + anchor.rw * dq.rw < 0
          ? -w
          : w;

      rx += dq.rx * dotSign;
      ry += dq.ry * dotSign;
      rz += dq.rz * dotSign;
      rw += dq.rw * dotSign;
      dx += dq.dx * dotSign;
      dy += dq.dy * dotSign;
      dz += dq.dz * dotSign;
      dw += dq.dw * dotSign;

      if (doLbs) {
        const rp = quatRotateVec({ x: dq.rx, y: dq.ry, z: dq.rz, w: dq.rw }, { x: px, y: py, z: pz });
        lx += (rp.x + dq.tx) * w;
        ly += (rp.y + dq.ty) * w;
        lz += (rp.z + dq.tz) * w;
      }
    }

    // Normalize dual quaternion real part
    const rLen = Math.hypot(rx, ry, rz, rw) || 1;
    const invR = 1.0 / rLen;
    rx *= invR; ry *= invR; rz *= invR; rw *= invR;
    dx *= invR; dy *= invR; dz *= invR; dw *= invR;

    // Extract translation vector t = 2 * d * conj(r)
    const tx = 2.0 * (-dw * rx + dx * rw - dy * rz + dz * ry);
    const ty = 2.0 * (-dw * ry + dx * rz + dy * rw - dz * rx);
    const tz = 2.0 * (-dw * rz - dx * ry + dy * rx + dz * rw);

    const dqRot = quatRotateVec({ x: rx, y: ry, z: rz, w: rw }, { x: px, y: py, z: pz });
    const qx = dqRot.x + tx;
    const qy = dqRot.y + ty;
    const qz = dqRot.z + tz;

    if (doLbs) {
      outP[i3] = lx + (qx - lx) * blendAlpha;
      outP[i3 + 1] = ly + (qy - ly) * blendAlpha;
      outP[i3 + 2] = lz + (qz - lz) * blendAlpha;
    } else {
      outP[i3] = qx;
      outP[i3 + 1] = qy;
      outP[i3 + 2] = qz;
    }
  }

  // Recompute intermediate normals right before contact pass for accurate outward bulge direction
  recomputeAreaWeightedNormals(outP, mesh.indices, deformer.dqsNormScratch);

  // -------------------------------------------------------------------------
  // STEP 5: 2× Gauss–Seidel Contact Passes + V_cap Annular Cheek Bulge
  // -------------------------------------------------------------------------
  const proxies: ContactSphereProxy[] = [];
  // Add fingertip pulp & middle-phalanx capsule proxies for every digit
  for (const spec of FINGER_SPECS) {
    for (let j = 0; j < 3; j++) {
      const b = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[j]]];
      const f = frames[b.index];
      const len = Math.hypot(b.tail.x - b.head.x, b.tail.y - b.head.y, b.tail.z - b.head.z);
      const dir = {
        x: (b.tail.x - b.head.x) / (len || 1),
        y: (b.tail.y - b.head.y) / (len || 1),
        z: (b.tail.z - b.head.z) / (len || 1),
      };
      // Two spheres per phalanx smoothly covering pulp/cheek contact surfaces
      const subTs = j === 2 ? [0.45, 0.92] : [0.35, 0.72];
      for (const st of subTs) {
        const local = { x: dir.x * len * st, y: dir.y * len * st, z: dir.z * len * st };
        const rp = quatRotateVec(f.quat, local);
        const r = spec.radii[j] + (spec.radii[Math.min(j + 1, 3)] - spec.radii[j]) * st;
        proxies.push({
          finger: spec.name,
          cx: f.pos.x + rp.x,
          cy: f.pos.y + rp.y,
          cz: f.pos.z + rp.z,
          radius: r * 0.94,
        });
      }
    }
  }
  // Add central palm cushion proxies (70/30 tips vs palm equilibrium split!)
  const palmFrame = frames[BONE_INDEX_BY_ID.palm];
  const palmLocalCenters: Array<[Vec3, number]> = [
    [{ x: 0.4, y: 5.2, z: 0.15 }, 1.48],
    [{ x: -0.9, y: 5.0, z: 0.25 }, 1.42],
    [{ x: 1.9, y: 3.8, z: 0.85 }, 1.56],
    [{ x: -2.2, y: 3.9, z: 0.55 }, 1.24],
  ];
  for (const [lc, r] of palmLocalCenters) {
    const rp = quatRotateVec(palmFrame.quat, lc);
    proxies.push({
      finger: 'palm',
      cx: palmFrame.pos.x + rp.x,
      cy: palmFrame.pos.y + rp.y,
      cz: palmFrame.pos.z + rp.z,
      radius: r,
    });
  }

  const tgtP = deformer.contactTargetPressure;
  const tgtAO = deformer.contactTargetAO;
  tgtP.fill(0);
  tgtAO.fill(0);

  let activeContactVerts = 0;
  let maxPenetrationCm = 0;
  let maxBulgeCm = 0;
  const disp: [number, number, number] = [0, 0, 0];

  // 2 Gauss–Seidel contact passes: cheeks (50/50) -> tips-to-palm (70/30) -> thumb-to-MP (88/12)
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < n; i++) {
      const fId = deformer.vertFingerId[i];
      if (fId === 5 && pass === 0) continue; // Only check palm against curled tips on pass >= 1 (or keep both)
      const myFinger: FingerName | 'palm' = fId < 5 ? FINGER_LIST[fId] : 'palm';

      const i3 = i * 3;
      const vx = outP[i3];
      const vy = outP[i3 + 1];
      const vz = outP[i3 + 2];
      const nx = deformer.dqsNormScratch[i3];
      const ny = deformer.dqsNormScratch[i3 + 1];
      const nz = deformer.dqsNormScratch[i3 + 2];
      const nailMask = mesh.nailRigidMask[i];
      const webGuard = 1.0 - clamp(mesh.webMask ? mesh.webMask[i] : 0, 0, 1);
      // Skip aggressive contact flattening inside interdigital web clefts!
      if (webGuard < 0.04) continue;

      disp[0] = 0; disp[1] = 0; disp[2] = 0;
      let hitP = 0;
      let hitAO = 0;

      for (let pi = 0; pi < proxies.length; pi++) {
        const pr = proxies[pi];
        if (pr.finger === myFinger) continue;

        // Smooth wide quintic upper-palm border falloff (eliminates cellophane-tape flat facets on upper palm!)
        let palmBorderFade = 1.0;
        if (myFinger === 'palm') {
          palmBorderFade = 1.0 - smootherstep(5.4, 8.0, pr.cy);
        } else if (pr.finger === 'palm') {
          palmBorderFade = 1.0 - smootherstep(5.8, 8.4, vy);
        }
        if (palmBorderFade < 0.02) continue;

        const dApprox = Math.abs(vx - pr.cx) + Math.abs(vy - pr.cy) + Math.abs(vz - pr.cz);
        if (dApprox > (pr.radius + 0.9) * 1.75) continue;

        // Weighted Signorini-KKT equilibrium ratios (Vol II Ch 4.1)
        let kRatio = 0.50;
        let maxDepth = 0.26; // septum-lock ceiling 2.6 mm on pulps
        if (myFinger === 'thumb' && pr.finger !== 'palm' && pr.finger !== 'index') {
          kRatio = 0.88; // Thumb pulp conforms 88% against rigid dorsal MP crest!
        } else if (myFinger !== 'thumb' && myFinger !== 'palm' && pr.finger === 'thumb') {
          kRatio = myFinger === 'index' ? 0.50 : 0.12;
        } else if (myFinger !== 'palm' && pr.finger === 'palm') {
          kRatio = 0.70;
        } else if (myFinger === 'palm' && pr.finger !== 'palm') {
          kRatio = 0.30;
          maxDepth = 0.35; // 3.5 mm palm tissue ceiling
        }

        const pairScale = webGuard * palmBorderFade;
        const res = resolveContactSphereVertex(
          vx, vy, vz,
          nx, ny, nz,
          pr.cx, pr.cy, pr.cz,
          pr.radius,
          Math.max(0.45, pr.radius * 0.85),
          kRatio * pairScale * (pass === 0 ? 0.65 : 0.55),
          maxDepth,
          nailMask,
          disp,
        );
        if (res.penetration > maxPenetrationCm) maxPenetrationCm = res.penetration;
        if (res.bulge > maxBulgeCm) maxBulgeCm = res.bulge;
        if (res.pressure * pairScale > hitP) hitP = res.pressure * pairScale;
        if (res.ao * pairScale > hitAO) hitAO = res.ao * pairScale;
      }

      if (disp[0] !== 0 || disp[1] !== 0 || disp[2] !== 0) {
        outP[i3] += disp[0];
        outP[i3 + 1] += disp[1];
        outP[i3 + 2] += disp[2];
        if (hitP > tgtP[i]) tgtP[i] = hitP;
        if (hitAO > tgtAO[i]) tgtAO[i] = hitAO;
        if (pass === 1 && hitP > 0.02) activeContactVerts++;
      }
    }
  }

  // Gentle localized volume-preserving Taubin smoothing (2 passes, λ=0.50, μ=-0.53) strictly inside
  // MCP4/MCP5, thumb-index web, and upper palm bending collars using precomputed zero-GC CSR lists!
  {
    const actV = deformer.collarActiveVerts;
    const off = deformer.collarAdjOffsets;
    const nbs = deformer.collarAdjNeighbors;
    const dlt = deformer.collarDeltaScratch;
    const cW = deformer.collarSmoothWeights;
    const actLen = actV.length;
    for (let it = 0; it < 2; it++) {
      for (let phase = 0; phase < 2; phase++) {
        const scale = phase === 0 ? 0.50 : -0.53;
        for (let k = 0; k < actLen; k++) {
          const i = actV[k];
          const i3 = i * 3;
          const start = off[k];
          const end = off[k + 1];
          const deg = end - start;
          if (deg === 0) { dlt[k * 3] = dlt[k * 3 + 1] = dlt[k * 3 + 2] = 0; continue; }
          let sx = 0, sy = 0, sz = 0;
          for (let e = start; e < end; e++) {
            const nb3 = nbs[e] * 3;
            sx += outP[nb3];
            sy += outP[nb3 + 1];
            sz += outP[nb3 + 2];
          }
          const invDeg = 1.0 / deg;
          const f = scale * cW[i];
          dlt[k * 3] = (sx * invDeg - outP[i3]) * f;
          dlt[k * 3 + 1] = (sy * invDeg - outP[i3 + 1]) * f;
          dlt[k * 3 + 2] = (sz * invDeg - outP[i3 + 2]) * f;
        }
        for (let k = 0; k < actLen; k++) {
          const i3 = actV[k] * 3;
          outP[i3] += dlt[k * 3];
          outP[i3 + 1] += dlt[k * 3 + 1];
          outP[i3 + 2] += dlt[k * 3 + 2];
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // STEP 6: Prony Viscoelastic Contact Attribute Easing (τ_fast=0.06s, τ_slow=0.35s)
  // -------------------------------------------------------------------------
  const alphaFast = dt <= 0 ? 1.0 : 1.0 - Math.exp(-Math.min(0.1, dt) / 0.06);
  const alphaSlow = dt <= 0 ? 1.0 : 1.0 - Math.exp(-Math.min(0.1, dt) / 0.35);
  for (let i = 0; i < n; i++) {
    const f = deformer.contactFastP[i] + (tgtP[i] - deformer.contactFastP[i]) * alphaFast;
    const s = deformer.contactSlowP[i] + (tgtP[i] - deformer.contactSlowP[i]) * alphaSlow;
    deformer.contactFastP[i] = f;
    deformer.contactSlowP[i] = s;
    const pSmooth = clamp(f * 0.65 + s * 0.35, 0, 1);

    const aoPrev = deformer.contactPrevAO[i];
    const aoSmooth = clamp(aoPrev + (tgtAO[i] - aoPrev) * alphaFast, 0, 1);
    deformer.contactPrevAO[i] = aoSmooth;

    outC[i * 2] = pSmooth;
    outC[i * 2 + 1] = aoSmooth;
  }

  // -------------------------------------------------------------------------
  // STEP 7: Post-Contact Area-Weighted Smooth Vertex Normals!
  // -------------------------------------------------------------------------
  recomputeAreaWeightedNormals(outP, mesh.indices, outN);

  return { activeContactVerts, maxPenetrationCm, maxBulgeCm };
}
