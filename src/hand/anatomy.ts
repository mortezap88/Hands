/**
 * Part I Unified Anatomical Blueprint for a Realistic Right Human Hand
 * (Chapters 1–4 integrated directly into the sculpted SDF, skeletal hierarchy,
 *  skinning weights, and optical/vascular vertex attributes).
 *
 * Pure DOM / Three.js-free module so geometry math, skeletal ratios, convergence,
 * and skinning weights can be unit-tested deterministically.
 *
 * Coordinate system (right hand, palm facing viewer +Z, fingers pointing +Y):
 *   +X = radial side (thumb)
 *   -X = ulnar side (pinky)
 *   +Y = distal (toward fingertips)
 *   -Y = proximal (toward wrist & forearm)
 *   +Z = palmar / volar (palm surface)
 *   -Z = dorsal (back of hand, knuckles, veins, nails)
 *
 * Units: centimeters (1 scene unit = 10 mm; HAND_LEN = 19.3 cm = 193 mm).
 */

import {
  CARPAL_LANDMARKS,
  DIGIT_MORPHOMETRY,
  MM_TO_SCENE,
  evaluateDistalArchZ,
} from './osteology';
import { sampleDorsalVeinDAG } from './vascular';
import {
  clamp,
  smootherstep,
  smin2,
  smax2,
  taubinFairMesh,
  recomputeAreaWeightedNormals,
} from './geometryMath';

export type FingerName = 'thumb' | 'index' | 'middle' | 'ring' | 'pinky';

export type BoneId =
  | 'forearm'
  | 'wrist'
  | 'palm'
  | 'ring_cmc'
  | 'pinky_cmc'
  | 'thumb_cmc'
  | 'thumb_mcp'
  | 'thumb_ip'
  | 'index_mcp'
  | 'index_pip'
  | 'index_dip'
  | 'middle_mcp'
  | 'middle_pip'
  | 'middle_dip'
  | 'ring_mcp'
  | 'ring_pip'
  | 'ring_dip'
  | 'pinky_mcp'
  | 'pinky_pip'
  | 'pinky_dip';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface BoneDef {
  id: BoneId;
  index: number;
  parentIndex: number; // -1 for root
  head: Vec3;
  tail: Vec3;
  localOffset: Vec3;
  flexAxis: Vec3;
  abductAxis: Vec3;
  twistAxis: Vec3;
  radius: number;
  finger?: FingerName;
  joint?: 'cmc' | 'mcp' | 'pip' | 'dip' | 'ip';
}

export interface FingerSpec {
  name: FingerName;
  bones: [BoneId, BoneId, BoneId];
  tip: Vec3;
  /** Smoothly tapered dorsal-to-palmar base radii: [base(mcp/cmc), pip/mcp, dip/ip, tip]. */
  radii: [number, number, number, number];
  /** Lateral flattening ratio (width / thickness). */
  widthScale: number;
  /** Palmar web anchor height (15-25% of finger length distal to MCP). */
  webPalmarY: number;
  nailDir: Vec3;
  nailRight: Vec3;
  nailLength: number;
  nailWidth: number;
}

export const BONE_COUNT = 20;

// ---------------------------------------------------------------------------
// Chapter 1.3 — Radiographic Landmarks from Table 1.1 (Buryanov & Kotiuk 2010)
// ---------------------------------------------------------------------------
// Middle MCP sits at y = 9.15 cm (apex of knuckle arch, ~2.6 cm carpal + 6.4 cm MC3).
// Knuckle drops relative to Middle MCP: Index = -3.0 mm, Ring = -6.5 mm, Pinky = -15.0 mm.
// Asymmetric distal transverse arch (a_uln ~= 2.2 * a_rad): MC5 drops sharply palmarly (+Z)!
const MIDDLE_MCP_Y = 9.15;

export const LANDMARKS = {
  wristBase: { x: 0.0, y: -5.4, z: -0.14 },
  wrist: { x: 0.0, y: 0.0, z: -0.06 },
  palmCenter: { x: 0.05, y: 4.85, z: 0.04 },
  scaphoidTubercle: CARPAL_LANDMARKS.scaphoidTubercle,

  // Ray I — Thumb (MC1 anchored palmarly on trapezium, MC1 ~= PP3 = 4.31 cm!)
  thumb_cmc: { x: 2.08, y: 1.62, z: 0.96 },
  thumb_mcp: { x: 4.32, y: 4.98, z: 1.78 }, // shaft len = ~4.14 cm (~PP3!)
  thumb_ip: { x: 5.26, y: 7.72, z: 2.06 },  // PP1 = ~2.91 cm
  thumb_tip: { x: 5.76, y: 9.88, z: 2.18 }, // DP1 + pulp = ~2.22 cm (reaches ~79% PP2 when upright)

  // Ray II — Index (fan +6.5 deg radial, drop -3.0 mm, radial arch drop)
  index_mcp: { x: 2.66, y: MIDDLE_MCP_Y + DIGIT_MORPHOMETRY.index.mcpDropYmm * MM_TO_SCENE, z: -0.18 + evaluateDistalArchZ(0.62) },
  index_pip: { x: 2.98, y: 12.80, z: -0.04 }, // PP2 = 3.95 cm
  index_dip: { x: 3.14, y: 15.01, z: 0.02 },  // MP2 = 2.21 cm
  index_tip: { x: 3.24, y: 16.97, z: 0.04 },  // DP2 + pulp = 1.96 cm

  // Ray III — Middle (0 deg axial, arch apex highest dorsally -Z!)
  middle_mcp: { x: 0.54, y: MIDDLE_MCP_Y, z: -0.18 + evaluateDistalArchZ(0.0) },
  middle_pip: { x: 0.58, y: 13.46, z: -0.10 }, // PP3 = 4.31 cm
  middle_dip: { x: 0.60, y: 15.95, z: -0.05 }, // MP3 = 2.49 cm
  middle_tip: { x: 0.60, y: 18.00, z: -0.02 }, // DP3 + pulp = 2.05 cm

  // Ray IV — Ring (fan -6.0 deg ulnar, drop -6.5 mm, steeper ulnar arch drop)
  ring_mcp: { x: -1.48, y: MIDDLE_MCP_Y + DIGIT_MORPHOMETRY.ring.mcpDropYmm * MM_TO_SCENE, z: -0.18 + evaluateDistalArchZ(-0.56) },
  ring_pip: { x: -1.72, y: 12.44, z: 0.06 },   // PP4 = 3.94 cm
  ring_dip: { x: -1.86, y: 14.90, z: 0.11 },   // MP4 = 2.46 cm
  ring_tip: { x: -1.96, y: 16.90, z: 0.14 },   // DP4 + pulp = 2.00 cm

  // Ray V — Pinky (fan -12.5 deg ulnar, steep -15.0 mm drop, sharp palmar drop!)
  pinky_mcp: { x: -3.26, y: MIDDLE_MCP_Y + DIGIT_MORPHOMETRY.pinky.mcpDropYmm * MM_TO_SCENE, z: -0.18 + evaluateDistalArchZ(-1.0) },
  pinky_pip: { x: -3.72, y: 10.86, z: 0.42 },  // PP5 = 3.21 cm
  pinky_dip: { x: -3.98, y: 12.54, z: 0.48 },  // MP5 = 1.68 cm
  pinky_tip: { x: -4.16, y: 14.39, z: 0.52 },  // DP5 + pulp = 1.85 cm

  // Dynamic CMC4/CMC5 cupping hinge roots (Ch 1.2)
  ring_cmc: { x: -1.08, y: 2.02, z: 0.18 },
  pinky_cmc: { x: -1.68, y: 1.98, z: 0.42 },
};

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function norm(v: Vec3): Vec3 {
  const l = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / l, y: v.y / l, z: v.z / l };
}

function addScaled(a: Vec3, b: Vec3, s: number): Vec3 {
  return { x: a.x + b.x * s, y: a.y + b.y * s, z: a.z + b.z * s };
}

function orthoNorm(v: Vec3, u: Vec3): Vec3 {
  return norm(addScaled(v, u, -dot(v, u)));
}

// Resting thumbnail rotated ~54 deg out of the finger dorsal plane (Ch 1.7B)
const THUMB_NAIL_DIR = norm({ x: 0.72, y: -0.10, z: -0.68 });
const THUMB_VOLAR_DIR = norm({ x: -THUMB_NAIL_DIR.x, y: -THUMB_NAIL_DIR.y, z: -THUMB_NAIL_DIR.z });

/**
 * Skew each digit's flexion hinge plane subtly toward the single SCAPHOID TUBERCLE
 * anchor so curling into a Fist converges rays II–V onto one anatomical point (Ch 1.8)!
 * Basis-independent: flexAxis = norm(cross(boneDir, pulpNormal)).
 */
function makeFingerAxes(head: Vec3, tail: Vec3, scaphoidSkew = 0): {
  flexAxis: Vec3;
  abductAxis: Vec3;
  twistAxis: Vec3;
} {
  const dir = norm(sub(tail, head));
  const palmN = norm({ x: scaphoidSkew, y: 0, z: 1.0 });
  const flexAxis = norm(cross(dir, palmN));
  const abductAxis = norm(cross(flexAxis, dir));
  return { flexAxis, abductAxis, twistAxis: dir };
}

function makeThumbHingeAxes(head: Vec3, tail: Vec3): {
  flexAxis: Vec3;
  abductAxis: Vec3;
  twistAxis: Vec3;
} {
  const dir = norm(sub(tail, head));
  const volar = orthoNorm(THUMB_VOLAR_DIR, dir);
  let flexAxis = norm(cross(dir, volar));
  // Explicit Vol II Ch 2.1 dot-product sign-guard: +theta must rotate dir TOWARD volar/pulp!
  const dPos = norm(cross(flexAxis, dir));
  if (dot(dPos, volar) < 0) {
    flexAxis = { x: -flexAxis.x, y: -flexAxis.y, z: -flexAxis.z };
  }
  const abductAxis = norm(cross(flexAxis, dir));
  return { flexAxis, abductAxis, twistAxis: dir };
}

function makeBone(
  id: BoneId,
  index: number,
  parentIndex: number,
  head: Vec3,
  tail: Vec3,
  parentHead: Vec3 | null,
  radius: number,
  axes: { flexAxis: Vec3; abductAxis: Vec3; twistAxis: Vec3 },
  finger?: FingerName,
  joint?: BoneDef['joint'],
): BoneDef {
  return {
    id,
    index,
    parentIndex,
    head,
    tail,
    localOffset: parentHead ? sub(head, parentHead) : { ...head },
    flexAxis: axes.flexAxis,
    abductAxis: axes.abductAxis,
    twistAxis: axes.twistAxis,
    radius,
    finger,
    joint,
  };
}

const WORLD_AXES = {
  flexAxis: { x: 1, y: 0, z: 0 },
  abductAxis: { x: 0, y: 0, z: 1 },
  twistAxis: { x: 0, y: 1, z: 0 },
};

// Oblique CMC4/CMC5 cupping hinge axes (~18 deg skewed so flexing pulls pinky palmarly AND radially!)
const CMC4_AXES = {
  flexAxis: norm({ x: 0.30, y: 0.94, z: 0.14 }),
  abductAxis: norm({ x: 0, y: 0, z: 1 }),
  twistAxis: norm({ x: -0.14, y: 0.18, z: 0.97 }),
};
const CMC5_AXES = {
  flexAxis: norm({ x: 0.34, y: 0.92, z: 0.18 }),
  abductAxis: norm({ x: 0, y: 0, z: 1 }),
  twistAxis: norm({ x: -0.16, y: 0.22, z: 0.96 }),
};

// Hollister skewed non-orthogonal CMC1 gimbal axes
const THUMB_CMC_AXES = {
  flexAxis: norm({ x: 0.36, y: 0.16, z: 0.92 }),
  abductAxis: norm({ x: -0.06, y: -0.99, z: 0.12 }),
  twistAxis: norm(sub(LANDMARKS.thumb_mcp, LANDMARKS.thumb_cmc)),
};

export const BONE_DEFS: readonly BoneDef[] = [
  makeBone('forearm', 0, -1, LANDMARKS.wristBase, LANDMARKS.wrist, null, 2.55, WORLD_AXES),
  makeBone('wrist', 1, 0, LANDMARKS.wrist, LANDMARKS.palmCenter, LANDMARKS.wristBase, 2.48, WORLD_AXES),
  makeBone('palm', 2, 1, LANDMARKS.wrist, LANDMARKS.middle_mcp, LANDMARKS.wrist, 3.55, WORLD_AXES),

  // Dynamic ulnar palm cupping hinges (CMC4 max ~15 deg, CMC5 max ~30 deg)
  makeBone('ring_cmc', 3, 2, LANDMARKS.ring_cmc, LANDMARKS.ring_mcp, LANDMARKS.wrist, 1.05, CMC4_AXES, 'ring', 'cmc'),
  makeBone('pinky_cmc', 4, 2, LANDMARKS.pinky_cmc, LANDMARKS.pinky_mcp, LANDMARKS.wrist, 0.95, CMC5_AXES, 'pinky', 'cmc'),

  // Ray I — Thumb (independent proximal root off carpal trapezium)
  makeBone('thumb_cmc', 5, 2, LANDMARKS.thumb_cmc, LANDMARKS.thumb_mcp, LANDMARKS.wrist, 1.48, THUMB_CMC_AXES, 'thumb', 'cmc'),
  makeBone('thumb_mcp', 6, 5, LANDMARKS.thumb_mcp, LANDMARKS.thumb_ip, LANDMARKS.thumb_cmc, 1.14, makeThumbHingeAxes(LANDMARKS.thumb_mcp, LANDMARKS.thumb_ip), 'thumb', 'mcp'),
  makeBone('thumb_ip', 7, 6, LANDMARKS.thumb_ip, LANDMARKS.thumb_tip, LANDMARKS.thumb_mcp, 0.96, makeThumbHingeAxes(LANDMARKS.thumb_ip, LANDMARKS.thumb_tip), 'thumb', 'ip'),

  // Ray II — Index (converges subtly toward scaphoid tubercle!)
  makeBone('index_mcp', 8, 2, LANDMARKS.index_mcp, LANDMARKS.index_pip, LANDMARKS.wrist, 0.96, makeFingerAxes(LANDMARKS.index_mcp, LANDMARKS.index_pip, -0.10), 'index', 'mcp'),
  makeBone('index_pip', 9, 8, LANDMARKS.index_pip, LANDMARKS.index_dip, LANDMARKS.index_mcp, 0.84, makeFingerAxes(LANDMARKS.index_pip, LANDMARKS.index_dip, -0.05), 'index', 'pip'),
  makeBone('index_dip', 10, 9, LANDMARKS.index_dip, LANDMARKS.index_tip, LANDMARKS.index_pip, 0.72, makeFingerAxes(LANDMARKS.index_dip, LANDMARKS.index_tip, -0.03), 'index', 'dip'),

  // Ray III — Middle (converges gently radial-side toward scaphoid tubercle)
  makeBone('middle_mcp', 11, 2, LANDMARKS.middle_mcp, LANDMARKS.middle_pip, LANDMARKS.wrist, 1.00, makeFingerAxes(LANDMARKS.middle_mcp, LANDMARKS.middle_pip, 0.04), 'middle', 'mcp'),
  makeBone('middle_pip', 12, 11, LANDMARKS.middle_pip, LANDMARKS.middle_dip, LANDMARKS.middle_mcp, 0.87, makeFingerAxes(LANDMARKS.middle_pip, LANDMARKS.middle_dip, 0.02), 'middle', 'pip'),
  makeBone('middle_dip', 13, 12, LANDMARKS.middle_dip, LANDMARKS.middle_tip, LANDMARKS.middle_pip, 0.73, makeFingerAxes(LANDMARKS.middle_dip, LANDMARKS.middle_tip, 0.01), 'middle', 'dip'),

  // Ray IV — Ring (child of dynamic CMC4 cupping hinge; converges toward scaphoid tubercle!)
  makeBone('ring_mcp', 14, 3, LANDMARKS.ring_mcp, LANDMARKS.ring_pip, LANDMARKS.ring_cmc, 0.92, makeFingerAxes(LANDMARKS.ring_mcp, LANDMARKS.ring_pip, 0.14), 'ring', 'mcp'),
  makeBone('ring_pip', 15, 14, LANDMARKS.ring_pip, LANDMARKS.ring_dip, LANDMARKS.ring_mcp, 0.80, makeFingerAxes(LANDMARKS.ring_pip, LANDMARKS.ring_dip, 0.08), 'ring', 'pip'),
  makeBone('ring_dip', 16, 15, LANDMARKS.ring_dip, LANDMARKS.ring_tip, LANDMARKS.ring_pip, 0.67, makeFingerAxes(LANDMARKS.ring_dip, LANDMARKS.ring_tip, 0.04), 'ring', 'dip'),

  // Ray V — Pinky (child of dynamic CMC5 cupping hinge; strongest convergence onto scaphoid!)
  makeBone('pinky_mcp', 17, 4, LANDMARKS.pinky_mcp, LANDMARKS.pinky_pip, LANDMARKS.pinky_cmc, 0.78, makeFingerAxes(LANDMARKS.pinky_mcp, LANDMARKS.pinky_pip, 0.28), 'pinky', 'mcp'),
  makeBone('pinky_pip', 18, 17, LANDMARKS.pinky_pip, LANDMARKS.pinky_dip, LANDMARKS.pinky_mcp, 0.68, makeFingerAxes(LANDMARKS.pinky_pip, LANDMARKS.pinky_dip, 0.14), 'pinky', 'pip'),
  makeBone('pinky_dip', 19, 18, LANDMARKS.pinky_dip, LANDMARKS.pinky_tip, LANDMARKS.pinky_pip, 0.58, makeFingerAxes(LANDMARKS.pinky_dip, LANDMARKS.pinky_tip, 0.08), 'pinky', 'dip'),
];

export const BONE_INDEX_BY_ID: Record<BoneId, number> = BONE_DEFS.reduce(
  (acc, b) => {
    acc[b.id] = b.index;
    return acc;
  },
  {} as Record<BoneId, number>,
);

// Vol II Ch 1.6: Broadened living finger volume (+8–12% II–V, +15–20% thumb shaft/pad!)
export const FINGER_SPECS: readonly FingerSpec[] = [
  {
    name: 'thumb',
    bones: ['thumb_cmc', 'thumb_mcp', 'thumb_ip'],
    tip: LANDMARKS.thumb_tip,
    radii: [1.38, 1.15, 1.01, 0.90],
    widthScale: 1.12,
    webPalmarY: 6.45,
    nailDir: THUMB_NAIL_DIR,
    nailRight: orthoNorm({ x: 0.68, y: 0.14, z: 0.72 }, THUMB_NAIL_DIR),
    nailLength: 1.28,
    nailWidth: 1.22,
  },
  {
    name: 'index',
    bones: ['index_mcp', 'index_pip', 'index_dip'],
    tip: LANDMARKS.index_tip,
    radii: [0.98, 0.85, 0.72, 0.63],
    widthScale: 0.93,
    webPalmarY: LANDMARKS.index_mcp.y + DIGIT_MORPHOMETRY.index.webOffsetDistalMm * MM_TO_SCENE,
    nailDir: norm({ x: 0.03, y: 0.02, z: -1.0 }),
    nailRight: norm({ x: 1.0, y: -0.06, z: 0.03 }),
    nailLength: 1.16,
    nailWidth: 0.94,
  },
  {
    name: 'middle',
    bones: ['middle_mcp', 'middle_pip', 'middle_dip'],
    tip: LANDMARKS.middle_tip,
    radii: [1.02, 0.89, 0.75, 0.66],
    widthScale: 0.92,
    webPalmarY: LANDMARKS.middle_mcp.y + DIGIT_MORPHOMETRY.middle.webOffsetDistalMm * MM_TO_SCENE,
    nailDir: norm({ x: 0.0, y: 0.01, z: -1.0 }),
    nailRight: norm({ x: 1.0, y: 0.0, z: 0.0 }),
    nailLength: 1.22,
    nailWidth: 0.99,
  },
  {
    name: 'ring',
    bones: ['ring_mcp', 'ring_pip', 'ring_dip'],
    tip: LANDMARKS.ring_tip,
    radii: [0.95, 0.82, 0.70, 0.61],
    widthScale: 0.92,
    webPalmarY: LANDMARKS.ring_mcp.y + DIGIT_MORPHOMETRY.ring.webOffsetDistalMm * MM_TO_SCENE,
    nailDir: norm({ x: -0.02, y: 0.01, z: -1.0 }),
    nailRight: norm({ x: 1.0, y: 0.04, z: -0.02 }),
    nailLength: 1.14,
    nailWidth: 0.92,
  },
  {
    name: 'pinky',
    bones: ['pinky_mcp', 'pinky_pip', 'pinky_dip'],
    tip: LANDMARKS.pinky_tip,
    radii: [0.80, 0.70, 0.60, 0.52],
    widthScale: 0.90,
    webPalmarY: LANDMARKS.pinky_mcp.y + DIGIT_MORPHOMETRY.pinky.webOffsetDistalMm * MM_TO_SCENE,
    nailDir: norm({ x: -0.04, y: 0.02, z: -1.0 }),
    nailRight: norm({ x: 1.0, y: 0.08, z: -0.04 }),
    nailLength: 0.98,
    nailWidth: 0.78,
  },
];

// ---------------------------------------------------------------------------
// C² SDF Primitives (Vol II Ch 1.1 — zero C⁰/C¹ Mach-band cliffs!)
// ---------------------------------------------------------------------------

const smoothstep = smootherstep;
const smin = smin2;
const smax = smax2;

/** Smoothly tapered capsule between a and b with radii r1 and r2. */
function sdRoundCone(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  r1: number,
  r2: number,
): number {
  const bax = bx - ax;
  const bay = by - ay;
  const baz = bz - az;
  const l2 = bax * bax + bay * bay + baz * baz || 1e-6;
  const pax = px - ax;
  const pay = py - ay;
  const paz = pz - az;
  const t = clamp((pax * bax + pay * bay + paz * baz) / l2, 0.0, 1.0);
  const cx = pax - bax * t;
  const cy = pay - bay * t;
  const cz = paz - baz * t;
  const r = r1 + (r2 - r1) * t;
  return Math.sqrt(cx * cx + cy * cy + cz * cz) - r;
}

/** Flattened oval tendon ribbon SDF (wide radioulnarly, shallow dorsovolarly). */
function sdTendonRibbon(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  halfWidth: number,
  halfThick: number,
): number {
  const bax = bx - ax;
  const bay = by - ay;
  const baz = bz - az;
  const l2 = bax * bax + bay * bay + baz * baz || 1e-6;
  const t = clamp(((px - ax) * bax + (py - ay) * bay + (pz - az) * baz) / l2, 0, 1);
  const cx = px - (ax + bax * t);
  const cy = py - (ay + bay * t);
  const cz = pz - (az + baz * t);
  const sx = cx / Math.max(0.05, halfWidth);
  const sz = cz / Math.max(0.03, halfThick);
  const dNorm = Math.sqrt(sx * sx + (cy * cy) / (halfThick * halfThick) + sz * sz);
  return (dNorm - 1.0) * Math.min(halfWidth, halfThick);
}

/**
 * Chapter 1.4, 2.4C, 2.6, 3.2, 3.4, 3.5 — Sculpted Finger Tube SDF:
 *  - Cleland's fat firewall: thinner dorsal bone-hugging half (-Z) vs fuller
 *    pressurized palmar fibro-adipose pillows (+Z) along PP (A2) & MP (A4)!
 *  - Crisp bicondylar PIP & DIP dorsal diamond plateaus (flattened top table!)
 *  - Real 3D DOUBLE PIP hinge crease troughs & SINGLE DIP crease trough!
 *  - Pulley-locked straight A2/A4 palmar midline (ZERO curved banana arc!).
 */
function sdSculptedFingerTube(
  px: number,
  py: number,
  pz: number,
  spec: FingerSpec,
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  p3: Vec3,
): number {
  const [r0, r1, r2, r3] = spec.radii;
  const isThumb = spec.name === 'thumb';
  let bestD2 = Infinity;
  let bestR = r0;
  let bestT = 0;
  let bestSeg = 0;
  let bestDz = 0;
  let bestDx = 0;

  const checkSeg = (a: Vec3, b: Vec3, ra: number, rb: number, segIdx: number) => {
    const bax = b.x - a.x;
    const bay = b.y - a.y;
    const baz = b.z - a.z;
    const l2 = bax * bax + bay * bay + baz * baz || 1e-6;
    const pax = px - a.x;
    const pay = py - a.y;
    const paz = pz - a.z;
    const t = clamp((pax * bax + pay * bay + paz * baz) / l2, 0, 1);
    const cx = pax - bax * t;
    const cy = pay - bay * t;
    const cz = paz - baz * t;

    // Slight trapezoidal widening & dorsal flattening (bone table under thin skin!)
    const sx = cx / spec.widthScale;
    const sz = cz < 0 ? cz * 1.12 : cz * 0.96; // thinner dorsally, fuller palmarly!
    const d2 = sx * sx + cy * cy + sz * sz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestT = t;
      bestSeg = segIdx;
      bestDx = cx;
      bestDz = cz;

      let r = ra + (rb - ra) * t;

      // Chapter 2.4C: Symmetric bicondylar dorsal knuckle plateau across BOTH sides of PIP & DIP
      // so the joint never shows a discontinuous ring step between segments!
      if (!isThumb) {
        const dorsalMask = smoothstep(0.08, -0.36, cz);
        const centerFlat = Math.exp(-Math.pow(cx / (ra * 0.72), 2));
        let jEnv = 0;
        if (segIdx === 0) jEnv = Math.exp(-Math.pow((1 - t) / 0.19, 2)); // proximal side of PIP
        else if (segIdx === 1) {
          jEnv = Math.exp(-Math.pow(t / 0.19, 2)) + Math.exp(-Math.pow((1 - t) / 0.21, 2)) * 0.85; // PIP + proximal DIP
        } else if (segIdx === 2) {
          jEnv = Math.exp(-Math.pow(t / 0.21, 2)) * 0.85; // distal side of DIP
        }
        r += jEnv * (0.036 * dorsalMask + 0.018 * (1 - centerFlat) * dorsalMask);
      } else {
        const dorsalMask = smoothstep(0.08, -0.36, cz);
        let jEnv = 0;
        if (segIdx === 1) jEnv = Math.exp(-Math.pow((1 - t) / 0.20, 2));
        else if (segIdx === 2) jEnv = Math.exp(-Math.pow(t / 0.20, 2));
        r += jEnv * 0.032 * dorsalMask;
      }

      // Chapter 3.4B: Discrete palmar fibro-adipose pillows centered between zero-fat creases
      const palmarMask = smoothstep(0.08, 0.42, cz);
      if (!isThumb && (segIdx === 0 || segIdx === 1)) {
        const pillow = Math.sin(t * Math.PI);
        const amp = segIdx === 0 ? 0.052 : 0.042;
        r += pillow * pillow * amp * palmarMask;
      } else if (isThumb && segIdx === 1) {
        const pillow = Math.sin(t * Math.PI);
        r += pillow * pillow * 0.044 * palmarMask;
      }

      // Chapter 3.5: True 3D Palmar Hinge Crease Troughs — strictly gated to volar face ONLY!
      const volarCreaseMask = smoothstep(0.24, 0.58, cz);
      if (!isThumb && volarCreaseMask > 0.01) {
        const latMask = Math.exp(-Math.pow(cx / (r * 0.78), 2));
        if (segIdx === 0) {
          const cPipA = Math.exp(-Math.pow((t - 0.93) / 0.055, 2));
          r -= cPipA * 0.036 * volarCreaseMask * latMask;
        } else if (segIdx === 1) {
          const cPipB = Math.exp(-Math.pow((t - 0.07) / 0.055, 2));
          const cDipA = Math.exp(-Math.pow((t - 0.95) / 0.06, 2));
          r -= (cPipB * 0.036 + cDipA * 0.032) * volarCreaseMask * latMask;
        } else if (segIdx === 2) {
          const cDipB = Math.exp(-Math.pow((t - 0.05) / 0.06, 2));
          r -= cDipB * 0.032 * volarCreaseMask * latMask;
        }
      } else if (isThumb && volarCreaseMask > 0.01) {
        const latMask = Math.exp(-Math.pow(cx / (r * 0.78), 2));
        if (segIdx === 1) {
          r -= Math.exp(-Math.pow((t - 0.94) / 0.06, 2)) * 0.030 * volarCreaseMask * latMask;
        } else if (segIdx === 2) {
          r -= Math.exp(-Math.pow((t - 0.06) / 0.06, 2)) * 0.030 * volarCreaseMask * latMask;
        }
      }

      bestR = r;
    }
  };

  checkSeg(p0, p1, r0, r1, 0);
  checkSeg(p1, p2, r1, r2, 1);
  checkSeg(p2, p3, r2, r3, 2);

  void bestT;
  void bestSeg;
  void bestDz;
  void bestDx;
  return Math.sqrt(bestD2) - bestR;
}

/** Approximate smooth ellipsoid SDF. */
function sdEllipsoid(
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  cz: number,
  rx: number,
  ry: number,
  rz: number,
): number {
  const dx = (px - cx) / rx;
  const dy = (py - cy) / ry;
  const dz = (pz - cz) / rz;
  const k0 = Math.sqrt(dx * dx + dy * dy + dz * dz);
  if (k0 < 1e-6) return -Math.min(rx, ry, rz);
  const dx2 = dx / rx;
  const dy2 = dy / ry;
  const dz2 = dz / rz;
  const k1 = Math.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2);
  return (k0 * (k0 - 1.0)) / k1;
}

function pointToSegmentDist(
  px: number,
  py: number,
  pz: number,
  a: Vec3,
  b: Vec3,
): { dist: number; t: number } {
  const bax = b.x - a.x;
  const bay = b.y - a.y;
  const baz = b.z - a.z;
  const l2 = bax * bax + bay * bay + baz * baz || 1e-6;
  const t = clamp(((px - a.x) * bax + (py - a.y) * bay + (pz - a.z) * baz) / l2, 0, 1);
  const cx = a.x + bax * t;
  const cy = a.y + bay * t;
  const cz = a.z + baz * t;
  return {
    dist: Math.hypot(px - cx, py - cy, pz - cz),
    t,
  };
}

/**
 * Volume II Chapter 1 Signed Distance Field (strictly C² smoothstep/smin2/smax2):
 *  1.1: Zero C⁰/C¹ Mach-band cliffs anywhere on palm, tendons, or snuffbox.
 *  1.2: NO negative circular snuffbox pit — emergent shallow triangular shadow plane
 *       between elongated diverging positive Gaussian EPL & EPB/APL tendon ridges!
 *  1.3: Broad dorsal-ulnar super-ellipsoid ulnar head + monotonic wrist-to-palm waist.
 *  1.4: Low-pass filtered anterior wrist flexors (FCR, PL, FCU) with quintic collar taper
 *       and fanning palmaris longus (PL 2.8 -> 8 mm).
 *  1.5: Single smooth anisotropic Gaussian central palm basin (no triangular patch!).
 *  1.6: True 2:1 teardrop side-profile wedge (wrist ~35 mm, thenar peak 48-54 mm anchored
 *       flush to wrist crease, MC3 ~30 mm, fuller digits, broad C² U-saddles r >= 3.5 mm).
 *  1.7: Wide Boussinesq Gaussian dorsal vein relief from Catmull-Rom Murray DAG.
 */
export function handSDF(x: number, y: number, z: number): number {
  // 1. Vol II Ch 1.3 & 1.6 — Fuller 35 mm deep ovoid forearm/wrist + monotonic waist
  let d = sdEllipsoid(x, y, z, 0.0, -3.25, -0.14, 3.04, 5.15, 1.72);
  // Tilted wrist bridge (smoothly widens upward with zero pinched waist > 2 mm!)
  const tiltY = y - 0.17 * x;
  const wristBridge = sdEllipsoid(x, tiltY, z, 0.02, 0.85, -0.06, 3.22, 3.05, 1.70);
  d = smin(d, wristBridge, 1.35);

  // Vol II Ch 1.3 — Broad dorsal-ulnar super-ellipsoid ulnar head with elongated proximal tail
  // tapering seamlessly into the wrist collar (zero walnut step!)
  const ulnarDx = (x + 2.30) / 0.88;
  const ulnarDy = (y + 0.34) / 1.82;
  const ulnarDz = (z + 0.72) / 0.70;
  const ulnarSuper = (Math.pow(Math.abs(ulnarDx), 2.4) + Math.pow(Math.abs(ulnarDy), 2.2) + Math.pow(Math.abs(ulnarDz), 2.2));
  const ulnarHead = (Math.pow(Math.max(ulnarSuper, 1e-6), 1 / 2.25) - 1.0) * 0.72;
  const ulnarTail = sdRoundCone(x, y, z, -2.32, -3.15, -0.68, -2.28, -0.25, -0.72, 0.72, 0.80);
  const radialStyloid = sdEllipsoid(x, y, z, 2.74, 0.86, -0.14, 0.76, 1.28, 0.68);
  const listersTubercle = sdEllipsoid(x, y, z, 1.04, 0.18, -1.32, 0.38, 0.56, 0.24);
  // Pisiform & trapezium heels projecting anteriorly (+Z) anchoring wrist depth!
  const pisiformHeel = sdEllipsoid(x, y, z, -2.04, 0.92, 1.04, 0.78, 0.82, 0.72);
  const trapeziumHeel = sdEllipsoid(x, y, z, 1.98, 1.48, 1.18, 0.98, 0.95, 0.88);
  d = smin(d, ulnarHead, 1.18);
  d = smin(d, ulnarTail, 1.32);
  d = smin(d, radialStyloid, 1.02);
  d = smin(d, listersTubercle, 0.42);
  d = smin(d, pisiformHeel, 0.78);
  d = smin(d, trapeziumHeel, 0.92);

  // 2. Vol II Ch 1.6 — True 2:1 Teardrop Wedge Palm Scaffold (~30 mm MC3 core depth!)
  const uPalm = clamp(x / 3.4, -1.1, 1.1);
  const vPalm = clamp(y / MIDDLE_MCP_Y, 0, 1);
  const distalArchZ = evaluateDistalArchZ(uPalm);
  const longArchZ = -0.22 * Math.sin(vPalm * Math.PI);
  const zp = z - (distalArchZ * (0.25 + 0.75 * vPalm) + longArchZ);

  const palmMain = sdEllipsoid(x, y, zp, 0.04, 4.78, -0.04, 4.18, 4.42, 1.48);
  const palmUpper = sdEllipsoid(x, y, zp, -0.14, 7.45, -0.02, 4.02, 2.02, 1.24);
  d = smin(d, palmMain, 1.22);
  d = smin(d, palmUpper, 0.92);

  // Metacarpal structural bridges fanning smoothly to exact Table 1.1 MCP heads
  const mcpBridge2 = sdRoundCone(x, y, z, 0.78, 2.0, 0.02, LANDMARKS.index_mcp.x, LANDMARKS.index_mcp.y - 0.34, LANDMARKS.index_mcp.z, 1.48, 1.10);
  const mcpBridge3 = sdRoundCone(x, y, z, 0.08, 1.9, -0.08, LANDMARKS.middle_mcp.x, LANDMARKS.middle_mcp.y - 0.34, LANDMARKS.middle_mcp.z, 1.56, 1.14);
  const mcpBridge4 = sdRoundCone(x, y, z, -0.78, 1.9, 0.0, LANDMARKS.ring_mcp.x, LANDMARKS.ring_mcp.y - 0.34, LANDMARKS.ring_mcp.z, 1.44, 1.06);
  const mcpBridge5 = sdRoundCone(x, y, z, -1.60, 1.9, 0.18, LANDMARKS.pinky_mcp.x, LANDMARKS.pinky_mcp.y - 0.34, LANDMARKS.pinky_mcp.z, 1.28, 0.94);
  d = smin(d, mcpBridge2, 0.80);
  d = smin(d, mcpBridge3, 0.80);
  d = smin(d, mcpBridge4, 0.80);
  d = smin(d, mcpBridge5, 0.76);

  // 3. Vol II Ch 1.6 — Towering Teardrop Thenar Eminence Wedge anchored flush to wrist crease!
  // Creates true 2:1 sagittal teardrop taper (48–54 mm palm peak -> ~29–31 mm at MC3 -> ~13 mm tip!)
  const thenarWristAnchor = sdEllipsoid(x, y, z, 1.72, 1.95, 1.38, 1.96, 2.25, 1.52);
  const thenarPeak = sdEllipsoid(x, y, z, 2.15, 3.45, 1.44, 2.08, 2.65, 1.62);
  const thenarUpper = sdEllipsoid(x, y, z, 3.30, 4.92, 1.48, 1.62, 2.18, 1.36);
  d = smin(d, thenarWristAnchor, 1.12);
  d = smin(d, thenarPeak, 1.08);
  d = smin(d, thenarUpper, 0.96);

  // Deep triangular Adductor Pollicis wedge filling web 1 behind thumb shaft
  const adductor = sdRoundCone(x, y, z, 1.10, 4.30, 0.62, 3.78, 5.25, 1.14, 1.08, 0.86);
  d = smin(d, adductor, 0.92);

  // Fuller elongated Hypothenar Loaf anchored at pisiform
  const hypo1 = sdEllipsoid(x, y, z, -2.56, 3.05, 0.88, 1.24, 2.68, 1.14);
  const hypo2 = sdEllipsoid(x, y, z, -2.92, 5.32, 0.80, 1.12, 2.25, 1.02);
  d = smin(d, hypo1, 0.90);
  d = smin(d, hypo2, 0.84);

  // Four discrete distal palmar monticuli cushions directly below MCP pads
  const mont2 = sdEllipsoid(x, y, z, 2.54, 7.96, 0.76, 1.02, 0.92, 0.68);
  const mont3 = sdEllipsoid(x, y, z, 0.52, 8.26, 0.64, 1.06, 0.94, 0.66);
  const mont4 = sdEllipsoid(x, y, z, -1.42, 7.68, 0.78, 1.00, 0.90, 0.66);
  const mont5 = sdEllipsoid(x, y, z, -3.12, 6.86, 1.00, 0.88, 0.84, 0.62);
  d = smin(d, mont2, 0.64);
  d = smin(d, mont3, 0.64);
  d = smin(d, mont4, 0.64);
  d = smin(d, mont5, 0.62);

  // Vol II Ch 1.4 — Low-Pass Filtered Anterior Wrist Flexor Fan (zero LEGO bars!)
  // Wide Gaussian ridges (sigma_x 0.34–0.44 cm), gentle rest height (0.06–0.09 cm),
  // quintic S₂ taper through the collar rim, and fanning PL (2.8 -> 8 mm) into palm!
  if (z > 0.35 && y > -5.1 && y < 3.4) {
    const palmarGate = smootherstep(0.42, 1.25, z);
    const collarFade = smootherstep(-4.95, -2.65, y);
    const distalFade = 1.0 - smootherstep(1.35, 3.15, y);
    const env = palmarGate * collarFade * distalFade;
    if (env > 0.002) {
      const tPL = clamp((y + 1.0) / 3.4, 0, 1);
      const sigmaPL = 0.28 + 0.52 * smootherstep(0.0, 1.0, tPL); // fans 2.8 -> 8 mm!
      const hPL = 0.088 * Math.exp(-Math.pow((x - 0.08) / sigmaPL, 2)) * (1.0 - 0.45 * tPL);
      const hFCR = 0.072 * Math.exp(-Math.pow((x - (0.94 + 0.04 * tPL)) / 0.37, 2));
      const hFCU = 0.064 * Math.exp(-Math.pow((x + (1.62 + 0.14 * tPL)) / 0.42, 2));
      // Subtle shallow inter-tendon troughs (never sharp grooves!)
      const gRad = 0.022 * Math.exp(-Math.pow((x - 1.56) / 0.38, 2));
      const gMid = 0.024 * Math.exp(-Math.pow((x - 0.48) / 0.32, 2));
      d -= (hPL + hFCR + hFCU - gRad - gMid) * env;
    }
  }

  // Vol II Ch 1.5 — Single Silky Anisotropic Gaussian Central Palm Basin
  // Completely replaces sharp smax(-palmHollow) polygonal Mach-band triangle!
  if (z > 0.25 && y > 0.6 && y < 8.8) {
    const du = (x + 0.28) * 0.96 + (y - 5.05) * 0.28;
    const dv = -(x + 0.28) * 0.28 + (y - 5.05) * 0.96;
    const gauss = Math.exp(-0.5 * ((du * du) / (1.70 * 1.70) + (dv * dv) / (2.10 * 2.10)));
    const borderFade =
      smootherstep(0.85, 2.55, y) *
      (1.0 - smootherstep(6.65, 8.55, y)) *
      smootherstep(-3.15, -1.55, x) *
      (1.0 - smootherstep(1.25, 2.65, x));
    const zGate = smootherstep(0.35, 1.35, z);
    d += 0.34 * gauss * borderFade * zGate;
  }

  // 4. First Dorsal Interosseous (FDI) Almond Mound & Soft DI2-DI4 Gutters
  const fdiMound = sdEllipsoid(x, y, z, 2.74, 6.24, -0.22, 1.06, 1.72, 0.84);
  d = smin(d, fdiMound, 0.78);

  if (z < -0.55 && y > 2.0 && y < 8.5) {
    const gutterY = smootherstep(2.0, 4.4, y) * (1.0 - smootherstep(6.6, 8.5, y));
    const dorsalMask = smootherstep(-0.55, -1.18, z);
    const g23 = Math.exp(-Math.pow((x - 1.56) / 0.50, 2));
    const g34 = Math.exp(-Math.pow((x + 0.44) / 0.50, 2));
    const g45 = Math.exp(-Math.pow((x + 2.26) / 0.48, 2));
    d += (g23 * 0.068 + g34 * 0.072 + g45 * 0.062) * gutterY * dorsalMask;
  }

  // 5. Dorsal Extensor Tendon Fan (low-pass C² Gaussian ridges — soft under skin!)
  if (z < -0.45 && y > 0.2 && y < 9.4) {
    const dGate = smootherstep(-0.45, -1.15, z);
    const evalRidge = (ax: number, ay: number, bx: number, by: number, sigma: number, h: number): number => {
      const ex = bx - ax;
      const ey = by - ay;
      const l2 = ex * ex + ey * ey || 1e-6;
      const t = clamp(((x - ax) * ex + (y - ay) * ey) / l2, 0, 1);
      const dist = Math.hypot(x - (ax + ex * t), y - (ay + ey * t));
      const longEnv = smootherstep(0.0, 0.22, t) * (1.0 - smootherstep(0.80, 1.0, t));
      return h * Math.exp(-0.5 * (dist * dist) / (sigma * sigma)) * longEnv;
    };

    const hEdc2 = evalRidge(0.62, 1.15, LANDMARKS.index_mcp.x, LANDMARKS.index_mcp.y - 0.14, 0.30, 0.092);
    const hEip = evalRidge(0.40, 1.25, LANDMARKS.index_mcp.x - 0.22, LANDMARKS.index_mcp.y - 0.18, 0.22, 0.048);
    const hEdc3 = evalRidge(0.06, 1.15, LANDMARKS.middle_mcp.x, LANDMARKS.middle_mcp.y - 0.14, 0.32, 0.102);
    const hEdc4 = evalRidge(-0.46, 1.15, LANDMARKS.ring_mcp.x, LANDMARKS.ring_mcp.y - 0.14, 0.29, 0.090);
    const hEdm = evalRidge(-0.98, 1.15, LANDMARKS.pinky_mcp.x, LANDMARKS.pinky_mcp.y - 0.16, 0.26, 0.072);
    const hJt =
      evalRidge(1.78, 6.75, 0.56, 7.18, 0.26, 0.036) +
      evalRidge(0.28, 6.62, -1.14, 6.95, 0.26, 0.038) +
      evalRidge(-1.26, 6.18, -2.58, 6.42, 0.26, 0.034);

    // Combine softly without cliff steps
    const edcTotal = smax2(smax2(hEdc2, hEip, 0.03), smax2(hEdc3, smax2(hEdc4, hEdm, 0.03), 0.03), 0.03) + hJt * 0.65;
    d -= edcTotal * dGate;

    // Vol II Ch 1.2 — Anatomical Snuffbox: DELETED circular pit!
    // Emergent shallow triangular shadow plane framed by two elongated diverging positive Gaussian ridges:
    //   EPL: H = 0.06 -> 0.14 cm rest (pops to 0.20 cm in ext via shader!), sigma = 0.26 cm, length ~32 mm
    //   EPB/APL: H = 0.05 -> 0.12 cm rest (pops to 0.16 cm), sigma = 0.30 cm, spreading 11-13 mm!
    const hEpl = evalRidge(1.18, 0.55, 3.85, 4.35, 0.26, 0.115);
    const hEpb = evalRidge(2.26, 0.40, 4.22, 4.05, 0.30, 0.105);
    const snuffRidges = smax2(hEpl, hEpb, 0.045);
    d -= snuffRidges * smootherstep(-0.20, -0.95, z);

    // Tiny emergent flattening sink (<= 0.038 cm rest — ZERO punched clay hole!)
    const sU = (x - 2.48) * 0.72 + (y - 2.02) * 0.69;
    const sV = -(x - 2.48) * 0.69 + (y - 2.02) * 0.72;
    const triSink = Math.exp(-0.5 * ((sU * sU) / (0.62 * 0.62) + (sV * sV) / (1.05 * 1.05)));
    d += 0.034 * triSink * smootherstep(-0.35, -1.05, z);
  }

  // Broadened dorsal MCP knuckle heads (eccentric cam heads projecting gently dorsally)
  const mcpHeads: [Vec3, number][] = [
    [LANDMARKS.index_mcp, 0.96],
    [LANDMARKS.middle_mcp, 1.02],
    [LANDMARKS.ring_mcp, 0.92],
    [LANDMARKS.pinky_mcp, 0.78],
  ];
  for (const [m, r] of mcpHeads) {
    const knuckle = sdEllipsoid(x, y, z, m.x, m.y - 0.12, m.z - 0.24, r * 0.96, r * 0.78, r * 0.72);
    d = smin(d, knuckle, 0.54);
  }

  // 6. Vol II Ch 1.7 — Wide Boussinesq Gaussian Dorsal Venous Relief (zero sharp pipes!)
  if (z < -0.45 && y > -4.4 && y < 8.6) {
    const vein = sampleDorsalVeinDAG(x, y);
    if (vein.heightCm > 0.002) {
      const dorsalGate = smootherstep(-0.45, -1.05, z);
      d -= vein.heightCm * 0.68 * dorsalGate;
    }
  }

  // 7. Five sculpted continuous fingers (+10% thicker shafts, +18% thumb pad!)
  if (y > 0.2 || x > 1.2) {
    for (const spec of FINGER_SPECS) {
      const tip = spec.tip;
      const b0 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[0]]];
      const midX = (b0.head.x + tip.x) * 0.5;
      const midY = (b0.head.y + tip.y) * 0.5;
      const midZ = (b0.head.z + tip.z) * 0.5;
      const halfLen = Math.hypot(tip.x - b0.head.x, tip.y - b0.head.y, tip.z - b0.head.z) * 0.5 + 2.6;
      if (Math.hypot(x - midX, y - midY, z - midZ) - halfLen > d + 1.0) continue;

      const b1 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[1]]];
      const b2 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[2]]];

      let df = sdSculptedFingerTube(x, y, z, spec, b0.head, b1.head, b2.head, tip);

      // Asymmetric teardrop apical fingertip pulp dome
      const padOff = spec.name === 'thumb'
        ? { x: -0.20, y: -0.22, z: 0.18 }
        : { x: 0.0, y: -0.22, z: 0.15 };
      const pad = sdEllipsoid(
        x, y, z,
        tip.x + padOff.x,
        tip.y + padOff.y,
        tip.z + padOff.z,
        spec.radii[3] * spec.widthScale * 1.04,
        spec.radii[3] * 1.15,
        spec.radii[3] * 0.90,
      );
      df = smin(df, pad, 0.36);

      // Vol II Ch 1.6: Broad C² U-saddle blend at the web floor, tapering cleanly up finger shafts
      // so adjacent proximal phalanges never fuse into razor pinhole membranes!
      const shaftSep = smootherstep(spec.webPalmarY - 0.55, spec.webPalmarY + 0.85, y);
      const webBlend = spec.name === 'thumb' ? 0.96 : 0.42 * (1.0 - shaftSep) + 0.04 * shaftSep;
      d = smin(d, df, webBlend);
    }
  }

  // 8. Vol II Ch 1.6 — Broad C² U-Saddle Interdigital Commissures (widened inner U-fillet floors)
  const thumbWeb = sdRoundCone(x, y, z, 3.30, 4.95, 0.86, 2.58, 7.18, 0.08, 0.94, 0.54);
  d = smin(d, thumbWeb, 1.06);

  const ramp23 = sdRoundCone(x, y, z, 1.62, 8.20, -0.52, 1.62, 9.48, 0.24, 0.48, 0.42);
  const ramp34 = sdRoundCone(x, y, z, -0.46, 8.06, -0.50, -0.46, 9.28, 0.26, 0.45, 0.40);
  const ramp45 = sdRoundCone(x, y, z, -2.38, 7.36, -0.22, -2.38, 8.38, 0.44, 0.44, 0.39);
  d = smin(d, ramp23, 0.76);
  d = smin(d, ramp34, 0.74);
  d = smin(d, ramp45, 0.72);

  // 9. Soft Rolling C² Palmar Macro-Crease Troughs (sigma >= 0.72 cm >= 3x edge step -> zero diagonal zig-zag!)
  if (z > 0.20 && y > -1.0 && y < 9.5) {
    const zCrease = smootherstep(0.30, 1.35, z);
    const dwDist = Math.abs(y - (0.35 + 0.06 * x));
    if (dwDist < 1.85) {
      d += 0.020 * Math.exp(-(dwDist * dwDist) / 0.72) * smootherstep(-2.8, -1.4, x) * (1.0 - smootherstep(1.4, 2.8, x)) * zCrease;
    }
    const lt = clamp((y - 1.2) / 6.2, 0, 1);
    const lifeX = 2.02 - 1.56 * Math.pow(lt, 0.82) + 0.24 * Math.sin(lt * Math.PI);
    const lifeDist = Math.abs(x - lifeX);
    // sigma = 0.72 cm (= 3.0 * 0.24 cm edge step) -> 2 * sigma^2 = 1.04!
    if (y > 0.6 && y < 8.0 && lifeDist < 2.2) {
      d += 0.026 * Math.exp(-(lifeDist * lifeDist) / 1.04) * smootherstep(0.6, 2.2, y) * (1.0 - smootherstep(6.2, 8.0, y)) * zCrease;
    }
    const ht = clamp((x + 3.0) / 4.8, 0, 1);
    const heartY = 7.36 - 0.14 * (x + 1.2) + 0.09 * Math.pow(x - 0.5, 2);
    const heartDist = Math.abs(y - heartY);
    if (x > -3.4 && x < 2.4 && heartDist < 2.2) {
      d += 0.022 * Math.exp(-(heartDist * heartDist) / 1.04) * Math.sin(ht * Math.PI) * zCrease;
    }
    const hdt = clamp((x + 2.4) / 4.6, 0, 1);
    const headY = 5.95 + 0.22 * x - 0.05 * x * x;
    const headDist = Math.abs(y - headY);
    if (x > -2.8 && x < 2.6 && headDist < 2.2) {
      d += 0.020 * Math.exp(-(headDist * headDist) / 1.04) * Math.sin(hdt * Math.PI) * zCrease;
    }
  }

  // 10. Clean sculpted forearm base seated snugly inside bronze cuff
  const basePlane = -5.45 - y;
  d = smax(d, basePlane, 0.30);

  return d;
}

/** Exact analytical SDF gradient normal via tetrahedron central differences. */
export function handSDFNormal(x: number, y: number, z: number): Vec3 {
  const e = 0.04;
  const gx =
    handSDF(x + e, y - e, z - e) -
    handSDF(x - e, y - e, z + e) -
    handSDF(x - e, y + e, z - e) +
    handSDF(x + e, y + e, z + e);
  const gy =
    -handSDF(x + e, y - e, z - e) -
    handSDF(x - e, y - e, z + e) +
    handSDF(x - e, y + e, z - e) +
    handSDF(x + e, y + e, z + e);
  const gz =
    -handSDF(x + e, y - e, z - e) +
    handSDF(x - e, y - e, z + e) -
    handSDF(x - e, y + e, z - e) +
    handSDF(x + e, y + e, z + e);
  const len = Math.hypot(gx, gy, gz) || 1;
  return { x: gx / len, y: gy / len, z: gz / len };
}

/**
 * Volume II Ch 3.1: Rigid Diaphyseal Weight Locking + Narrow Quintic C² Hinge Bands!
 *  - Every finger/thumb bone shaft s in [0.18, 0.82] gets weight === 1.000 (ZERO neighbor bleed,
 *    eliminating rubber macaroni banana bends!).
 *  - Narrow quintic S₂ hinge bands centered on each joint crease:
 *    dorsal ±0.11, palmar ±0.14.
 */
export function computeSkinWeights(
  x: number,
  y: number,
  z: number,
): {
  indices: [number, number, number, number];
  weights: [number, number, number, number];
  ownerBone: number;
  axialS: number;
  palmarCreaseMask: number;
  dqsWeight: number;
} {
  const foreIdx = BONE_INDEX_BY_ID.forearm;
  const wristIdx = BONE_INDEX_BY_ID.wrist;
  const palmIdx = BONE_INDEX_BY_ID.palm;
  const cmc4Idx = BONE_INDEX_BY_ID.ring_cmc;
  const cmc5Idx = BONE_INDEX_BY_ID.pinky_cmc;

  if (y <= -2.1) {
    return {
      indices: [foreIdx, wristIdx, palmIdx, 0],
      weights: [1, 0, 0, 0],
      ownerBone: foreIdx,
      axialS: 0.5,
      palmarCreaseMask: 0,
      dqsWeight: 1.0,
    };
  }

  // Smooth C² proximal palm / forearm / thenar / CMC4 / CMC5 weight field helper
  const evalPalmField = (out: Float64Array) => {
    const foreFade = 1 - smootherstep(-2.1, 0.90, y);
    out[foreIdx] = Math.pow(foreFade, 1.35) * 4.5;

    const wristEnv = smootherstep(-1.75, 0.35, y) * (1 - smootherstep(0.55, 3.05, y));
    out[wristIdx] = wristEnv * 1.45;

    const px = clamp(x, -2.5, 2.25);
    const py = clamp(y, 1.85, 7.65);
    const pz = clamp(z, -0.65, 0.55);
    const dPalm = Math.hypot(x - px, y - py, z - pz);
    const palmBase = Math.exp(-(dPalm * dPalm) / (2 * 1.56 * 1.56));
    const palmYFade = smootherstep(0.15, 2.35, y) * (1 - smootherstep(8.2, 10.4, y));
    out[palmIdx] = palmBase * palmYFade * 1.35;

    // Smoothly blend CMC4/CMC5 cupping across the ENTIRE proximal metacarpal length (no single-ring snap!)
    const ulnarY = smootherstep(0.45, 3.85, y) * (1 - smootherstep(6.85, 9.25, y));
    out[cmc4Idx] = Math.exp(-Math.pow((x + 1.35) / 1.15, 2)) * ulnarY * 0.72;
    out[cmc5Idx] = Math.exp(-Math.pow((x + 2.75) / 1.38, 2)) * ulnarY * 1.08;

    // Soft thumb CMC1 muscular base pull across thenar eminence
    const bThumb = BONE_DEFS[BONE_INDEX_BY_ID.thumb_cmc];
    const dTh = pointToSegmentDist(x, y, z, bThumb.head, bThumb.tail).dist;
    const thGate = smootherstep(0.35, 2.45, y) * smootherstep(0.65, 2.35, x);
    out[bThumb.index] = Math.exp(-(dTh * dTh) / (2 * 1.52 * 1.52)) * thGate * 1.25;
  };

  // First check strict digit ownership for Ch 3.1 rigid diaphyseal lock (strictly s in [0.22, 0.78]!)
  let bestSpec: FingerSpec | null = null;
  let bestSeg = -1;
  let bestT = 0;
  let bestRawT = 0;
  let bestDist = Infinity;
  let bestLocalDz = 0;
  let bestMcpMin = -0.18;
  let bestRScale = 1.0;
  let secondMcpDist = Infinity;

  for (const spec of FINGER_SPECS) {
    const isThumb = spec.name === 'thumb';
    const mcpMin = spec.name === 'pinky' ? -0.24 : spec.name === 'ring' ? -0.21 : -0.18;
    for (let j = 0; j < 3; j++) {
      const b = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[j]]];
      const segTail = j === 2
        ? {
            x: b.tail.x + (b.tail.x - b.head.x) * 0.25,
            y: b.tail.y + (b.tail.y - b.head.y) * 0.25,
            z: b.tail.z + (b.tail.z - b.head.z) * 0.25,
          }
        : b.tail;
      const bax = segTail.x - b.head.x;
      const bay = segTail.y - b.head.y;
      const baz = segTail.z - b.head.z;
      const l2 = bax * bax + bay * bay + baz * baz || 1e-6;
      const rawT = ((x - b.head.x) * bax + (y - b.head.y) * bay + (z - b.head.z) * baz) / l2;
      const t = clamp(rawT, 0, 1);
      const cx = b.head.x + bax * t;
      const cy = b.head.y + bay * t;
      const cz = b.head.z + baz * t;
      const dist = Math.hypot(x - cx, y - cy, z - cz);

      // Ignore distal palm verts below widened MCP/CMC base blend zone
      if (!isThumb && j === 0 && rawT < mcpMin) continue;
      if (isThumb && j === 0 && rawT < 0.04) continue;

      const rScale = Math.max(spec.radii[j], spec.radii[Math.min(j + 1, 3)]) * 1.66 + 0.16;
      if (dist < rScale && dist < bestDist) {
        if (bestSpec && bestSpec.name !== spec.name && bestSeg === 0) {
          secondMcpDist = Math.min(secondMcpDist, bestDist);
        }
        bestDist = dist;
        bestSpec = spec;
        bestSeg = j;
        bestT = t;
        bestRawT = rawT;
        bestLocalDz = z - cz;
        bestMcpMin = mcpMin;
        bestRScale = rScale;
      } else if (bestSpec && bestSpec.name !== spec.name && !isThumb && j === 0) {
        secondMcpDist = Math.min(secondMcpDist, dist);
      }
    }
  }

  if (bestSpec) {
    const isThumb = bestSpec.name === 'thumb';
    const bCur = BONE_INDEX_BY_ID[bestSpec.bones[bestSeg]];
    const bPrev =
      bestSeg > 0
        ? BONE_INDEX_BY_ID[bestSpec.bones[bestSeg - 1]]
        : bestSpec.name === 'ring'
          ? cmc4Idx
          : bestSpec.name === 'pinky'
            ? cmc5Idx
            : palmIdx;
    const bNext = bestSeg < 2 ? BONE_INDEX_BY_ID[bestSpec.bones[bestSeg + 1]] : -1;

    // Widened quintic S₂ hinge band (±0.15 dorsal -> ±0.195 palmar) keeping s in [0.22, 0.78] strictly rigid!
    const palmarSignal = isThumb
      ? x * THUMB_VOLAR_DIR.x + bestLocalDz * THUMB_VOLAR_DIR.z
      : bestLocalDz;
    const pSmooth = smootherstep(-0.22, 0.30, palmarSignal);
    const hHalf = 0.15 + 0.045 * pSmooth;

    // Smooth radial fade for thumb proximal segments, outer/ulnar MCP base edges,
    // and narrow interdigital web septa where two MCPs meet.
    // CRITICAL: radialOuter MUST be <= bestRScale so radialFade reaches 0.000 strictly INSIDE the
    // capture boundary with zero C⁰ cliff against palm/index_mcp!
    const segR = Math.max(bestSpec.radii[bestSeg], bestSpec.radii[Math.min(bestSeg + 1, 3)]);
    const radialCore = isThumb ? segR * 1.02 : segR * 1.10;
    const radialOuter = bestRScale - 0.01;
    const septumGap = secondMcpDist - bestDist;
    const webSeptumFade =
      !isThumb && bestSeg === 0 && bestRawT < 0.36 && secondMcpDist < 2.2
        ? smootherstep(0.0, 0.58, septumGap) * (1.0 - smootherstep(0.18, 0.36, bestRawT)) +
          smootherstep(0.18, 0.36, bestRawT)
        : 1.0;
    const mcpBaseEdgeFade =
      !isThumb && bestSeg === 0 && bestRawT < 0.16
        ? (1.0 - smootherstep(radialCore, radialOuter, bestDist)) * (1.0 - smootherstep(-0.08, 0.16, bestRawT)) +
          smootherstep(-0.08, 0.16, bestRawT)
        : 1.0;
    const radialFade =
      isThumb && bestSeg <= 1
        ? 1.0 - smootherstep(radialCore, radialOuter, bestDist)
        : clamp(mcpBaseEdgeFade * webSeptumFade, 0, 1);

    // 1. Proximal hinge transition (s in [0, hHalf]) -> blends seamlessly [0.5, 1.0] to bCur
    if (bestSeg > 0 && bestT < hHalf) {
      const blend = 0.5 + 0.5 * smootherstep(0, hHalf, bestT);
      // Fade dqsDrop strictly to 0.000 at bestT = hHalf (zero step against rigid shaft!)
      const edgeFade = smootherstep(hHalf, 0.0, bestT);
      const dqsDrop = pSmooth * edgeFade * 0.32 * radialFade;
      const wCur = blend * radialFade;
      const wPrev = (1.0 - blend) * radialFade;
      const wPalm = 1.0 - radialFade;
      return {
        indices: [bCur, bPrev, palmIdx, 0],
        weights: [wCur, wPrev, wPalm, 0],
        ownerBone: blend >= 0.5 ? bCur : bPrev,
        axialS: bestT,
        palmarCreaseMask: pSmooth * edgeFade * radialFade,
        dqsWeight: 1.0 - dqsDrop,
      };
    }

    // 2. Distal hinge transition (s in [1 - hHalf, 1]) -> blends seamlessly [1.0, 0.5] with bNext
    if (bestSeg < 2 && bestT > 1.0 - hHalf) {
      const dEdge = 1.0 - bestT;
      const blend = 0.5 + 0.5 * smootherstep(0, hHalf, dEdge);
      const edgeFade = smootherstep(hHalf, 0.0, dEdge);
      const dqsDrop = pSmooth * edgeFade * 0.32 * radialFade;
      const wCur = blend * radialFade;
      const wNext = (1.0 - blend) * radialFade;
      const wPalm = 1.0 - radialFade;
      return {
        indices: [bCur, bNext, palmIdx, 0],
        weights: [wCur, wNext, wPalm, 0],
        ownerBone: blend >= 0.5 ? bCur : bNext,
        axialS: bestT,
        palmarCreaseMask: pSmooth * edgeFade * radialFade,
        dqsWeight: 1.0 - dqsDrop,
      };
    }

    // 3. Widened MCP base transition (fingers II-V proximal base into palm/CMC4/CMC5 with ulnar feathering!)
    if (bestSeg === 0 && !isThumb && bestRawT < 0.22) {
      const baseBlend = smootherstep(bestMcpMin, 0.20, bestRawT);
      // Specifically feather MCP5/MCP4 smoothly across the ulnar palm border & hypothenar edge
      const ulnarEdgeSoft =
        bestSpec.name === 'pinky'
          ? 1.0 - 0.38 * smootherstep(-2.35, -3.50, x) * (1.0 - smootherstep(-0.08, 0.20, bestRawT))
          : bestSpec.name === 'ring'
            ? 1.0 - 0.20 * smootherstep(-1.70, -2.75, x) * (1.0 - smootherstep(-0.08, 0.20, bestRawT))
            : 1.0;
      const blend = baseBlend * radialFade * ulnarEdgeSoft;

      const edgeFade = smootherstep(0.20, 0.0, Math.abs(bestRawT));
      const dqsDrop = pSmooth * edgeFade * smootherstep(bestMcpMin, -0.02, bestRawT) * 0.30;
      const palmarCrease = pSmooth * edgeFade * smootherstep(bestMcpMin * 0.7, 0.02, bestRawT);

      const ulnarY = smootherstep(0.45, 3.85, y) * (1 - smootherstep(6.85, 9.25, y));
      const pBaseW = 1.0 - blend;
      const wCmc4 = bestSpec.name === 'ring' ? pBaseW * Math.min(0.68, ulnarY * 0.68) : 0;
      const wCmc5 = bestSpec.name === 'pinky' ? pBaseW * Math.min(0.78, ulnarY * 0.78) : 0;
      const wPalm = Math.max(0, pBaseW - wCmc4 - wCmc5);
      return {
        indices: [bCur, bestSpec.name === 'ring' ? cmc4Idx : bestSpec.name === 'pinky' ? cmc5Idx : palmIdx, palmIdx, 0],
        weights: [blend, wCmc4 + wCmc5 > 0 ? wCmc4 + wCmc5 : wPalm, wCmc4 + wCmc5 > 0 ? wPalm : 0, 0],
        ownerBone: blend >= 0.5 ? bCur : palmIdx,
        axialS: bestT,
        palmarCreaseMask: palmarCrease,
        dqsWeight: 1.0 - dqsDrop,
      };
    }

    // 4. Thumb CMC1 base blends smoothly into the FULL evalPalmField (carrying wrist/forearm/palm!)
    //    Eliminates the 0.97 palm<->wrist zipper scar along the radial thumb/wrist edge!
    if (isThumb && bestSeg === 0) {
      const axialBlend = smootherstep(0.0, 0.44, bestT);
      const wThumb = axialBlend * radialFade;
      const bg = new Float64Array(BONE_COUNT);
      evalPalmField(bg);
      bg[bCur] = 0; // avoid double-counting thumb_cmc
      let bgSum = 0;
      for (let bi = 0; bi < BONE_COUNT; bi++) bgSum += bg[bi];
      const bgScale = bgSum > 1e-6 ? (1.0 - wThumb) / bgSum : 0;
      const blended = new Float64Array(BONE_COUNT);
      blended[bCur] = wThumb;
      if (bgScale > 0) {
        for (let bi = 0; bi < BONE_COUNT; bi++) blended[bi] += bg[bi] * bgScale;
      } else {
        blended[palmIdx] += 1.0 - wThumb;
      }
      const indices: [number, number, number, number] = [0, 0, 0, 0];
      const weights: [number, number, number, number] = [0, 0, 0, 0];
      for (let slot = 0; slot < 4; slot++) {
        let biBest = palmIdx;
        let bwBest = -1;
        for (let bi = 0; bi < BONE_COUNT; bi++) {
          if (blended[bi] > bwBest) { bwBest = blended[bi]; biBest = bi; }
        }
        indices[slot] = biBest;
        weights[slot] = bwBest > 0 ? bwBest : 0;
        blended[biBest] = -1;
      }
      const wSum = weights[0] + weights[1] + weights[2] + weights[3] || 1;
      return {
        indices,
        weights: [weights[0] / wSum, weights[1] / wSum, weights[2] / wSum, weights[3] / wSum],
        ownerBone: indices[0],
        axialS: bestT,
        palmarCreaseMask: 0,
        dqsWeight: 1.0,
      };
    }

    // 5. Exhaustive rigid diaphyseal shaft lock (covers ALL remaining s in [0.22, 0.78] & fingertip!)
    if (radialFade < 0.999) {
      const bg = new Float64Array(BONE_COUNT);
      evalPalmField(bg);
      bg[bCur] = 0;
      let bgSum = 0;
      for (let bi = 0; bi < BONE_COUNT; bi++) bgSum += bg[bi];
      const wBg = 1.0 - radialFade;
      const blended = new Float64Array(BONE_COUNT);
      blended[bCur] = radialFade;
      if (bgSum > 1e-6) {
        const s = wBg / bgSum;
        for (let bi = 0; bi < BONE_COUNT; bi++) blended[bi] += bg[bi] * s;
      } else {
        blended[palmIdx] += wBg;
      }
      const indices: [number, number, number, number] = [0, 0, 0, 0];
      const weights: [number, number, number, number] = [0, 0, 0, 0];
      for (let slot = 0; slot < 4; slot++) {
        let biBest = palmIdx;
        let bwBest = -1;
        for (let bi = 0; bi < BONE_COUNT; bi++) {
          if (blended[bi] > bwBest) { bwBest = blended[bi]; biBest = bi; }
        }
        indices[slot] = biBest;
        weights[slot] = bwBest > 0 ? bwBest : 0;
        blended[biBest] = -1;
      }
      const wSum = weights[0] + weights[1] + weights[2] + weights[3] || 1;
      return {
        indices,
        weights: [weights[0] / wSum, weights[1] / wSum, weights[2] / wSum, weights[3] / wSum],
        ownerBone: indices[0],
        axialS: bestT,
        palmarCreaseMask: 0,
        dqsWeight: 1.0,
      };
    }
    return {
      indices: [bCur, bPrev, bNext >= 0 ? bNext : bPrev, 0],
      weights: [1.0, 0.0, 0.0, 0.0],
      ownerBone: bCur,
      axialS: bestT,
      palmarCreaseMask: 0,
      dqsWeight: 1.0,
    };
  }

  // Smooth C² blending across forearm, wrist, palm, thenar, and dynamic CMC4/CMC5 ulnar cup
  const out = new Float64Array(BONE_COUNT);
  evalPalmField(out);

  const indices: [number, number, number, number] = [0, 0, 0, 0];
  const weights: [number, number, number, number] = [0, 0, 0, 0];

  for (let slot = 0; slot < 4; slot++) {
    let bestI = palmIdx;
    let bestW = -1;
    for (let i = 0; i < BONE_COUNT; i++) {
      if (out[i] > bestW) {
        bestW = out[i];
        bestI = i;
      }
    }
    indices[slot] = bestI;
    weights[slot] = bestW > 0 ? bestW : 0;
    out[bestI] = -1;
  }

  const sum = weights[0] + weights[1] + weights[2] + weights[3];
  if (sum < 1e-6) {
    return {
      indices: [palmIdx, foreIdx, wristIdx, 0],
      weights: [1, 0, 0, 0],
      ownerBone: palmIdx,
      axialS: 0.5,
      palmarCreaseMask: 0,
      dqsWeight: 1.0,
    };
  }
  const inv = 1 / sum;
  weights[0] *= inv;
  weights[1] *= inv;
  weights[2] *= inv;
  weights[3] *= inv;
  return {
    indices,
    weights,
    ownerBone: indices[0],
    axialS: 0.5,
    palmarCreaseMask: 0,
    dqsWeight: 1.0,
  };
}

/**
 * Chapter 3.1 + 4.3 + 4.4 + 4.6 vertex attributes:
 *   zones     = [thinness, palmMask, tactileDensityMask, perfusionMask]
 *   vascular  = [veinOpticalWeight, veinCaliberCm, glomusMask, glabrousMask]
 */
export function computeAnatomicalAttributes(
  x: number,
  y: number,
  z: number,
  nx: number,
  ny: number,
  nz: number,
): [number, number, number, number] {
  const probe1 = handSDF(x - nx * 0.55, y - ny * 0.55, z - nz * 0.55);
  const probe2 = handSDF(x - nx * 1.35, y - ny * 1.35, z - nz * 1.35);
  const thinness = clamp((probe1 + 0.55) * 0.65 + (probe2 + 1.35) * 0.55, 0, 1);

  const palmMask = clamp(nz * 1.45, -1, 1);

  let tipDistMin = 99;
  for (const f of FINGER_SPECS) {
    const dTip = Math.hypot(x - f.tip.x, y - f.tip.y, z - f.tip.z);
    if (dTip < tipDistMin) tipDistMin = dTip;
  }
  const fingertipFlush = clamp(1.0 - tipDistMin / 2.8, 0, 1);
  const knuckleFlush = Math.exp(-Math.pow((y - 8.5) / 1.4, 2)) * clamp(-nz, 0, 1) * 0.42;
  const thenarFlush = Math.exp(-Math.pow(Math.hypot(x - 2.3, y - 3.6) / 2.2, 2)) * clamp(nz, 0, 1) * 0.36;
  const hypoFlush = Math.exp(-Math.pow(Math.hypot(x + 2.6, y - 4.0) / 1.8, 2)) * clamp(nz, 0, 1) * 0.28;
  const perfusionMask = clamp(fingertipFlush * 0.95 + knuckleFlush + thenarFlush + hypoFlush, 0, 1);

  // Tactile Meissner/Merkel receptor density mask (peak fingertip pulps -> palm -> low dorsal)
  const tactileDensityMask = clamp(
    fingertipFlush * 1.0 + smoothstep(-0.1, 0.7, nz) * smoothstep(0.5, 4.0, y) * 0.25,
    0,
    1,
  );

  const baseFade = clamp((y + 4.8) / 1.4, 0, 1);
  return [
    thinness * baseFade,
    palmMask,
    tactileDensityMask,
    perfusionMask * (0.35 + 0.65 * baseFade) + 0.04 * clamp(ny, 0, 1),
  ];
}

export function computeVascularAttributes(
  x: number,
  y: number,
  z: number,
  nz: number,
): [number, number, number, number] {
  // Dorsal Murray DAG optical vein signal — strictly dorsal (-Z), ZERO central palmar veins!
  const dorsalGate = smoothstep(-0.08, -0.62, nz);
  let veinOpt = 0;
  let veinCaliber = 0;
  if (dorsalGate > 0.01) {
    const v = sampleDorsalVeinDAG(x, y);
    veinOpt = v.opticalWeight * dorsalGate;
    veinCaliber = v.caliberCm;
  } else if (nz > 0.35 && y < 0.8 && y > -4.6) {
    // Extremely faint inner-wrist radial/ulnar palmar edge margin only (not central palm!)
    const dW1 = Math.abs(x - 1.15);
    const dW2 = Math.abs(x + 1.05);
    const m = Math.exp(-Math.pow(Math.min(dW1, dW2) / 0.22, 2));
    veinOpt = m * 0.22 * smoothstep(-4.4, -2.5, y) * smoothstep(0.8, -0.5, y);
    veinCaliber = 0.07;
  }

  // Sucquet-Hoyer glomus shunt distribution (100/cm^2 nail bed, 75/cm^2 pulp, 0 forearm!)
  let tipDistMin = 99;
  for (const f of FINGER_SPECS) {
    const dTip = Math.hypot(x - f.tip.x, y - f.tip.y, z - f.tip.z);
    if (dTip < tipDistMin) tipDistMin = dTip;
  }
  const glomusMask = clamp(Math.exp(-Math.pow(tipDistMin / 1.55, 2)), 0, 1);

  // Chapter 3.1B: Hard glabrous palmar partition across mid-axial lateral seam
  const glabrousMask = smoothstep(-0.18, 0.22, nz) * smoothstep(-0.5, 1.2, y);

  return [veinOpt, veinCaliber, glomusMask, glabrousMask];
}

export interface HandMeshData {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  skinIndices: Uint16Array;
  skinWeights: Float32Array;
  zones: Float32Array;
  vascular: Float32Array;
  indices: Uint32Array;
  /** Per-vertex metadata for Vol II Ch 3 & Ch 4 unified CPU deformation pipeline. */
  ownerBone: Uint8Array;
  axialS: Float32Array;
  dqsWeight: Float32Array;
  palmarCreaseMask: Float32Array;
  nailRigidMask: Float32Array;
  /** Interdigital web-saddle protection mask (prevents contact pinching & crease tears). */
  webMask: Float32Array;
  vertexCount: number;
  triangleCount: number;
}

/**
 * Fast coarse-to-fine Surface Nets isosurface extractor on `handSDF`.
 */
export function buildHandMeshData(step = 0.24): HandMeshData {
  const minX = -5.8;
  const maxX = 8.2;
  const minY = -6.0;
  const maxY = 19.8;
  const minZ = -3.15;
  const maxZ = 4.65; // accommodates true 2:1 teardrop thenar wedge + forward thumb!

  const nx = Math.ceil((maxX - minX) / step) + 1;
  const ny = Math.ceil((maxY - minY) / step) + 1;
  const nz = Math.ceil((maxZ - minZ) / step) + 1;

  const strideZ = nx * ny;
  const total = nx * ny * nz;
  const field = new Float32Array(total);
  field.fill(10.0);

  const block = 4;
  const halfDiag = Math.sqrt(3) * step * block * 0.52;

  for (let bz = 0; bz < nz; bz += block) {
    const zMid = minZ + Math.min(bz + block * 0.5, nz - 1) * step;
    for (let by = 0; by < ny; by += block) {
      const yMid = minY + Math.min(by + block * 0.5, ny - 1) * step;
      for (let bx = 0; bx < nx; bx += block) {
        const xMid = minX + Math.min(bx + block * 0.5, nx - 1) * step;
        const dc = handSDF(xMid, yMid, zMid);
        if (Math.abs(dc) > halfDiag + step * 1.45) continue;

        const zEnd = Math.min(bz + block + 1, nz);
        const yEnd = Math.min(by + block + 1, ny);
        const xEnd = Math.min(bx + block + 1, nx);
        for (let iz = bz; iz < zEnd; iz++) {
          const z = minZ + iz * step;
          const zOff = iz * strideZ;
          for (let iy = by; iy < yEnd; iy++) {
            const y = minY + iy * step;
            const yOff = zOff + iy * nx;
            for (let ix = bx; ix < xEnd; ix++) {
              const idx = yOff + ix;
              if (field[idx] === 10.0) {
                field[idx] = handSDF(minX + ix * step, y, z);
              }
            }
          }
        }
      }
    }
  }

  const cubeVert = new Int32Array(total);
  cubeVert.fill(-1);

  const cornerOffsets: [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];

  const cubeEdges: [number, number][] = [
    [0, 1], [2, 3], [4, 5], [6, 7],
    [0, 2], [1, 3], [4, 6], [5, 7],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];

  const posArr: number[] = [];
  const val = new Float32Array(8);

  for (let iz = 0; iz < nz - 1; iz++) {
    const zOff = iz * strideZ;
    for (let iy = 0; iy < ny - 1; iy++) {
      const yOff = zOff + iy * nx;
      for (let ix = 0; ix < nx - 1; ix++) {
        const i0 = yOff + ix;
        const v0 = field[i0];
        if (v0 === 10.0) continue;

        val[0] = v0;
        val[1] = field[i0 + 1];
        val[2] = field[i0 + nx];
        val[3] = field[i0 + nx + 1];
        val[4] = field[i0 + strideZ];
        val[5] = field[i0 + strideZ + 1];
        val[6] = field[i0 + strideZ + nx];
        val[7] = field[i0 + strideZ + nx + 1];

        let mask = 0;
        for (let c = 0; c < 8; c++) {
          if (val[c] < 0) mask |= 1 << c;
        }
        if (mask === 0 || mask === 255) continue;
        let skip = false;
        for (let c = 0; c < 8; c++) {
          if (val[c] === 10.0) {
            skip = true;
            break;
          }
        }
        if (skip) continue;

        let cx = 0;
        let cy = 0;
        let cz = 0;
        let count = 0;
        for (let e = 0; e < 12; e++) {
          const [a, b] = cubeEdges[e];
          const va = val[a];
          const vb = val[b];
          if ((va < 0) === (vb < 0)) continue;
          const t = va / (va - vb);
          const ca = cornerOffsets[a];
          const cb = cornerOffsets[b];
          cx += ca[0] + (cb[0] - ca[0]) * t;
          cy += ca[1] + (cb[1] - ca[1]) * t;
          cz += ca[2] + (cb[2] - ca[2]) * t;
          count++;
        }
        if (count === 0) continue;

        let vx = minX + (ix + cx / count) * step;
        let vy = minY + (iy + cy / count) * step;
        let vz = minZ + (iz + cz / count) * step;

        const gradX = (val[1] - val[0]) + (val[3] - val[2]) + (val[5] - val[4]) + (val[7] - val[6]);
        const gradY = (val[2] - val[0]) + (val[3] - val[1]) + (val[6] - val[4]) + (val[7] - val[5]);
        const gradZ = (val[4] - val[0]) + (val[5] - val[1]) + (val[6] - val[2]) + (val[7] - val[3]);
        const gLen = Math.hypot(gradX, gradY, gradZ);
        if (gLen > 1e-4) {
          const dVal = handSDF(vx, vy, vz);
          const corr = clamp(dVal * 0.85, -step * 0.45, step * 0.45);
          vx -= (gradX / gLen) * corr;
          vy -= (gradY / gLen) * corr;
          vz -= (gradZ / gLen) * corr;
        }

        cubeVert[i0] = posArr.length / 3;
        posArr.push(vx, vy, vz);
      }
    }
  }

  const idxArr: number[] = [];
  const pushQuad = (a: number, b: number, c: number, d: number, flip: boolean) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) {
      idxArr.push(a, c, b, a, d, c);
    } else {
      idxArr.push(a, b, c, a, c, d);
    }
  };

  for (let iz = 1; iz < nz - 1; iz++) {
    const zOff = iz * strideZ;
    for (let iy = 1; iy < ny - 1; iy++) {
      const yOff = zOff + iy * nx;
      for (let ix = 1; ix < nx - 1; ix++) {
        const i0 = yOff + ix;
        const v0 = field[i0];
        if (v0 === 10.0) continue;

        const vx = field[i0 + 1];
        if (vx !== 10.0 && (v0 < 0) !== (vx < 0)) {
          pushQuad(
            cubeVert[i0 - nx - strideZ],
            cubeVert[i0 - strideZ],
            cubeVert[i0],
            cubeVert[i0 - nx],
            v0 > 0,
          );
        }
        const vy = field[i0 + nx];
        if (vy !== 10.0 && (v0 < 0) !== (vy < 0)) {
          pushQuad(
            cubeVert[i0 - 1 - strideZ],
            cubeVert[i0 - 1],
            cubeVert[i0],
            cubeVert[i0 - strideZ],
            v0 < 0,
          );
        }
        const vz = field[i0 + strideZ];
        if (vz !== 10.0 && (v0 < 0) !== (vz < 0)) {
          pushQuad(
            cubeVert[i0 - 1 - nx],
            cubeVert[i0 - nx],
            cubeVert[i0],
            cubeVert[i0 - 1],
            v0 > 0,
          );
        }
      }
    }
  }

  const vertexCount = posArr.length / 3;
  const positions = new Float32Array(posArr);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const skinIndices = new Uint16Array(vertexCount * 4);
  const skinWeights = new Float32Array(vertexCount * 4);
  const zones = new Float32Array(vertexCount * 4);
  const vascular = new Float32Array(vertexCount * 4);
  const ownerBone = new Uint8Array(vertexCount);
  const axialS = new Float32Array(vertexCount);
  const dqsWeight = new Float32Array(vertexCount);
  const palmarCreaseMask = new Float32Array(vertexCount);
  const nailRigidMask = new Float32Array(vertexCount);
  const webMask = new Float32Array(vertexCount);
  const fairWeights = new Float32Array(vertexCount);
  const thenarMidPalmWeights = new Float32Array(vertexCount);
  const origNormals = new Float32Array(vertexCount * 3);

  // Compute initial analytical normals for consistent winding orientation check
  for (let i = 0; i < vertexCount; i++) {
    const n = handSDFNormal(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    normals[i * 3] = n.x;
    normals[i * 3 + 1] = n.y;
    normals[i * 3 + 2] = n.z;
    origNormals[i * 3] = n.x;
    origNormals[i * 3 + 1] = n.y;
    origNormals[i * 3 + 2] = n.z;
  }

  const indices = new Uint32Array(idxArr);
  for (let t = 0; t < indices.length; t += 3) {
    const i0 = indices[t];
    const i1 = indices[t + 1];
    const i2 = indices[t + 2];

    const e1x = positions[i1 * 3] - positions[i0 * 3];
    const e1y = positions[i1 * 3 + 1] - positions[i0 * 3 + 1];
    const e1z = positions[i1 * 3 + 2] - positions[i0 * 3 + 2];
    const e2x = positions[i2 * 3] - positions[i0 * 3];
    const e2y = positions[i2 * 3 + 1] - positions[i0 * 3 + 1];
    const e2z = positions[i2 * 3 + 2] - positions[i0 * 3 + 2];

    const fx = e1y * e2z - e1z * e2y;
    const fy = e1z * e2x - e1x * e2z;
    const fz = e1x * e2y - e1y * e2x;

    const avgNx = normals[i0 * 3] + normals[i1 * 3] + normals[i2 * 3];
    const avgNy = normals[i0 * 3 + 1] + normals[i1 * 3 + 1] + normals[i2 * 3 + 1];
    const avgNz = normals[i0 * 3 + 2] + normals[i1 * 3 + 2] + normals[i2 * 3 + 2];

    if (fx * avgNx + fy * avgNy + fz * avgNz < 0) {
      indices[t + 1] = i2;
      indices[t + 2] = i1;
    }
  }

  // Compute per-vertex skin weights + fairing stiffness mask (0.25x around sharp nails/creases!)
  for (let i = 0; i < vertexCount; i++) {
    const px = positions[i * 3];
    const py = positions[i * 3 + 1];
    const pz = positions[i * 3 + 2];
    const nx = normals[i * 3];
    const nz = normals[i * 3 + 2];

    const sw = computeSkinWeights(px, py, pz);
    skinIndices[i * 4] = sw.indices[0];
    skinIndices[i * 4 + 1] = sw.indices[1];
    skinIndices[i * 4 + 2] = sw.indices[2];
    skinIndices[i * 4 + 3] = sw.indices[3];
    skinWeights[i * 4] = sw.weights[0];
    skinWeights[i * 4 + 1] = sw.weights[1];
    skinWeights[i * 4 + 2] = sw.weights[2];
    skinWeights[i * 4 + 3] = sw.weights[3];
    ownerBone[i] = sw.ownerBone;
    axialS[i] = sw.axialS;
    dqsWeight[i] = sw.dqsWeight;
    palmarCreaseMask[i] = sw.palmarCreaseMask;

    // Identify rigid keratin nail plate backing (Ch 4.1: zero soft contact flattening under nails!)
    let nailMask = 0;
    for (const spec of FINGER_SPECS) {
      const b2 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[2]]];
      const cx = b2.head.x * 0.42 + spec.tip.x * 0.58;
      const cy = b2.head.y * 0.42 + spec.tip.y * 0.58;
      const cz = b2.head.z * 0.42 + spec.tip.z * 0.58;
      const dN = Math.hypot(px - cx, py - cy, pz - cz);
      if (dN < spec.nailLength * 0.65) {
        const dorsalDot = nx * spec.nailDir.x + normals[i * 3 + 1] * spec.nailDir.y + nz * spec.nailDir.z;
        const m = smootherstep(0.28, 0.72, dorsalDot) * (1.0 - smootherstep(spec.nailLength * 0.42, spec.nailLength * 0.65, dN));
        if (m > nailMask) nailMask = m;
      }
    }
    nailRigidMask[i] = nailMask;

    // Identify interdigital web-saddle vertices (2-3, 3-4, 4-5, and thumb-index web clefts)
    const dW23 = Math.hypot(px - 1.62, py - 8.95, pz + 0.10);
    const dW34 = Math.hypot(px + 0.46, py - 8.80, pz + 0.08);
    const dW45 = Math.hypot(px + 2.38, py - 8.08, pz + 0.14);
    const dW12 = Math.hypot(px - 2.75, py - 6.95, pz - 0.12);
    const w23 = 1.0 - smootherstep(0.45, 1.35, dW23);
    const w34 = 1.0 - smootherstep(0.45, 1.32, dW34);
    const w45 = 1.0 - smootherstep(0.45, 1.30, dW45);
    const w12 = 1.0 - smootherstep(0.55, 1.48, dW12);
    webMask[i] = Math.max(w23, w34, w45, w12 * 0.85);

    // Localized Taubin fairing mask over thenar perimeter (Life Line), mid-palm transition,
    // AND dorsal MCP4/MCP5 arch to eliminate voxel ripple & sawtooth seams!
    const palmFrontGate = smootherstep(-0.05, 0.55, nz);
    const thenarArcT = clamp((py - 1.2) / 6.2, 0, 1);
    const lifeArcX = 2.02 - 1.56 * Math.pow(thenarArcT, 0.82) + 0.24 * Math.sin(thenarArcT * Math.PI);
    const nearLife = Math.exp(-Math.pow((px - lifeArcX) / 1.45, 2)) * smootherstep(0.4, 1.8, py) * (1.0 - smootherstep(6.6, 8.2, py));
    const nearMidPalm = Math.exp(-Math.pow((px + 0.15) / 2.65, 2) - Math.pow((py - 4.95) / 2.55, 2));
    const dorsalUlnarKnuckles =
      smootherstep(-0.05, -0.55, nz) *
      smootherstep(-0.8, -2.0, px) *
      smootherstep(6.4, 7.3, py) *
      (1.0 - smootherstep(9.0, 9.9, py));
    thenarMidPalmWeights[i] = Math.max(Math.max(nearLife, nearMidPalm * 0.85) * palmFrontGate, dorsalUlnarKnuckles * 0.9) * (1.0 - nailMask);

    // Reduce Taubin fairing weight to 0.25x on sharp nail folds and palmar flexion creases!
    const sharpFeature = Math.max(nailMask, sw.palmarCreaseMask);
    fairWeights[i] = 1.0 - 0.75 * sharpFeature;
  }

  // Vol II Ch 1.1: 3 passes of global Taubin λ|μ volume-preserving mesh fairing (lambda=0.50, mu=-0.53)
  taubinFairMesh(positions, indices, 3, 0.50, -0.53, fairWeights);
  // 2 additional localized Taubin fairing passes along thenar perimeter & mid-palm transition (zero sawtooth!)
  taubinFairMesh(positions, indices, 2, 0.50, -0.53, thenarMidPalmWeights);

  // Re-audit post-fairing triangle winding & strip any collapsed zero-area triangles in web saddles
  const cleanIdx: number[] = [];
  for (let t = 0; t < indices.length; t += 3) {
    let i0 = indices[t];
    let i1 = indices[t + 1];
    let i2 = indices[t + 2];
    if (i0 === i1 || i1 === i2 || i2 === i0) continue;

    const e1x = positions[i1 * 3] - positions[i0 * 3];
    const e1y = positions[i1 * 3 + 1] - positions[i0 * 3 + 1];
    const e1z = positions[i1 * 3 + 2] - positions[i0 * 3 + 2];
    const e2x = positions[i2 * 3] - positions[i0 * 3];
    const e2y = positions[i2 * 3 + 1] - positions[i0 * 3 + 1];
    const e2z = positions[i2 * 3 + 2] - positions[i0 * 3 + 2];

    const fx = e1y * e2z - e1z * e2y;
    const fy = e1z * e2x - e1x * e2z;
    const fz = e1x * e2y - e1y * e2x;
    const area2 = Math.hypot(fx, fy, fz);
    if (area2 < 1e-8) continue;

    const avgNx = origNormals[i0 * 3] + origNormals[i1 * 3] + origNormals[i2 * 3];
    const avgNy = origNormals[i0 * 3 + 1] + origNormals[i1 * 3 + 1] + origNormals[i2 * 3 + 1];
    const avgNz = origNormals[i0 * 3 + 2] + origNormals[i1 * 3 + 2] + origNormals[i2 * 3 + 2];
    if (fx * avgNx + fy * avgNy + fz * avgNz < 0) {
      const tmp = i1;
      i1 = i2;
      i2 = tmp;
    }
    cleanIdx.push(i0, i1, i2);
  }
  const finalIndices = new Uint32Array(cleanIdx);

  // Recompute smooth area-weighted vertex normals directly on faired, winding-verified mesh!
  recomputeAreaWeightedNormals(positions, finalIndices, normals);

  // Constrained Graph-Laplacian Smoothing on Skin Weights, dqsWeight, & palmarCreaseMask!
  // Eliminates ALL Voronoi if-cutoff weight cliffs across thumb-index edge, radial wrist, MCP5,
  // CMC5, interdigital webs, and palm, while preserving 100% rigid diaphyseal shaft cores!
  {
    const adj: number[][] = Array.from({ length: vertexCount }, () => []);
    for (let t = 0; t < finalIndices.length; t += 3) {
      const a = finalIndices[t];
      const b = finalIndices[t + 1];
      const c = finalIndices[t + 2];
      if (!adj[a].includes(b)) adj[a].push(b);
      if (!adj[a].includes(c)) adj[a].push(c);
      if (!adj[b].includes(a)) adj[b].push(a);
      if (!adj[b].includes(c)) adj[b].push(c);
      if (!adj[c].includes(a)) adj[c].push(a);
      if (!adj[c].includes(b)) adj[c].push(b);
    }

    // Build lock mask: ONLY forearm root (y <= -2.1) and clear rigid diaphyseal finger shafts stay locked!
    const lockMask = new Uint8Array(vertexCount);
    const thumbCmcIdx = BONE_INDEX_BY_ID.thumb_cmc;
    const foreRootIdx = BONE_INDEX_BY_ID.forearm;
    for (let i = 0; i < vertexCount; i++) {
      const px = positions[i * 3];
      const py = positions[i * 3 + 1];
      const ob = ownerBone[i];
      const s = axialS[i];
      if (ob === foreRootIdx && py <= -2.1) {
        lockMask[i] = 1;
        continue;
      }
      const def = BONE_DEFS[ob];
      if (def.finger && ob !== thumbCmcIdx && skinWeights[i * 4] >= 0.999) {
        const isDistalOrMid = def.joint === 'pip' || def.joint === 'dip' || def.joint === 'ip' || def.id === 'thumb_mcp';
        const isClearMcpShaft = def.joint === 'mcp' && s >= 0.42 && s <= 0.78 && py > 9.95 && !(px < -2.0 && py < 10.6);
        if ((isDistalOrMid && s >= 0.22 && s <= 0.78) || isClearMcpShaft) {
          lockMask[i] = 1;
        }
      }
    }

    // Expand full BONE_COUNT weight matrix
    const W0 = new Float32Array(vertexCount * BONE_COUNT);
    const W1 = new Float32Array(vertexCount * BONE_COUNT);
    for (let i = 0; i < vertexCount; i++) {
      const i4 = i * 4;
      const base = i * BONE_COUNT;
      for (let slot = 0; slot < 4; slot++) {
        const w = skinWeights[i4 + slot];
        if (w > 0) W0[base + skinIndices[i4 + slot]] += w;
      }
    }

    // 14 passes of uniform graph-Laplacian diffusion (spreads transitions across 6-8+ edge rings!)
    let srcW = W0;
    let dstW = W1;
    for (let iter = 0; iter < 14; iter++) {
      dstW.set(srcW);
      for (let i = 0; i < vertexCount; i++) {
        if (lockMask[i]) continue;
        const nbs = adj[i];
        const deg = nbs.length;
        if (deg === 0) continue;
        const base = i * BONE_COUNT;
        const invDeg = 1.0 / deg;
        const alpha = 0.55;
        for (let b = 0; b < BONE_COUNT; b++) {
          let sum = 0;
          for (let k = 0; k < deg; k++) sum += srcW[nbs[k] * BONE_COUNT + b];
          dstW[base + b] = srcW[base + b] + alpha * (sum * invDeg - srcW[base + b]);
        }
      }
      const tmp = srcW;
      srcW = dstW;
      dstW = tmp;
    }

    // Re-pack top-4 weights normalized strictly to 1.0000
    for (let i = 0; i < vertexCount; i++) {
      if (lockMask[i]) continue;
      const base = i * BONE_COUNT;
      const i4 = i * 4;
      let sum = 0;
      for (let slot = 0; slot < 4; slot++) {
        let bestB = 0;
        let bestVal = -1;
        for (let b = 0; b < BONE_COUNT; b++) {
          const val = srcW[base + b];
          if (val > bestVal) { bestVal = val; bestB = b; }
        }
        skinIndices[i4 + slot] = bestB;
        skinWeights[i4 + slot] = bestVal > 0 ? bestVal : 0;
        sum += skinWeights[i4 + slot];
        srcW[base + bestB] = -1;
      }
      if (sum > 1e-6) {
        const inv = 1.0 / sum;
        skinWeights[i4] *= inv;
        skinWeights[i4 + 1] *= inv;
        skinWeights[i4 + 2] *= inv;
        skinWeights[i4 + 3] *= inv;
      } else {
        skinIndices[i4] = BONE_INDEX_BY_ID.palm;
        skinWeights[i4] = 1.0;
        skinWeights[i4 + 1] = skinWeights[i4 + 2] = skinWeights[i4 + 3] = 0;
      }
      ownerBone[i] = skinIndices[i4];
    }

    // Smooth dqsWeight & palmarCreaseMask (6 passes) so zero abrupt 1.0->0.65 crease steps survive!
    const dqsTmp = new Float32Array(vertexCount);
    const crTmp = new Float32Array(vertexCount);
    for (let iter = 0; iter < 6; iter++) {
      dqsTmp.set(dqsWeight);
      crTmp.set(palmarCreaseMask);
      for (let i = 0; i < vertexCount; i++) {
        if (lockMask[i]) continue;
        const nbs = adj[i];
        const deg = nbs.length;
        if (deg === 0) continue;
        let ds = 0;
        let cs = 0;
        for (let k = 0; k < deg; k++) {
          ds += dqsWeight[nbs[k]];
          cs += palmarCreaseMask[nbs[k]];
        }
        dqsTmp[i] = dqsWeight[i] + 0.52 * (ds / deg - dqsWeight[i]);
        crTmp[i] = palmarCreaseMask[i] + 0.52 * (cs / deg - palmarCreaseMask[i]);
      }
      dqsWeight.set(dqsTmp);
      palmarCreaseMask.set(crTmp);
    }
  }

  // Populate UVs & anatomical/vascular vertex attributes using faired geometry & normals
  for (let i = 0; i < vertexCount; i++) {
    const px = positions[i * 3];
    const py = positions[i * 3 + 1];
    const pz = positions[i * 3 + 2];
    const nx = normals[i * 3];
    const ny = normals[i * 3 + 1];
    const nz = normals[i * 3 + 2];

    uvs[i * 2] = (px - minX) / (maxX - minX);
    uvs[i * 2 + 1] = (py - minY) / (maxY - minY);

    const zn = computeAnatomicalAttributes(px, py, pz, nx, ny, nz);
    zones[i * 4] = zn[0];
    zones[i * 4 + 1] = zn[1];
    zones[i * 4 + 2] = zn[2];
    zones[i * 4 + 3] = zn[3];

    const vc = computeVascularAttributes(px, py, pz, nz);
    vascular[i * 4] = vc[0];
    vascular[i * 4 + 1] = vc[1];
    vascular[i * 4 + 2] = vc[2];
    vascular[i * 4 + 3] = vc[3];
  }

  return {
    positions,
    normals,
    uvs,
    skinIndices,
    skinWeights,
    zones,
    vascular,
    indices: finalIndices,
    ownerBone,
    axialS,
    dqsWeight,
    palmarCreaseMask,
    nailRigidMask,
    webMask,
    vertexCount,
    triangleCount: finalIndices.length / 3,
  };
}
