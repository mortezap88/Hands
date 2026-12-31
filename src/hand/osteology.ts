/**
 * Chapter 1: Osteology & Architectural Proportion
 * Pure, DOM-free anatomical skeleton model grounded in:
 *  - Buryanov & Kotiuk (2010) radiographic ratios (DP = 1.0, HAND_LEN = 193 mm)
 *  - Three orthogonal structural arches (proximal carpal trough, asymmetric distal
 *    metacarpal rainbow with a_uln ~= 2.2 * a_rad, longitudinal arch)
 *  - "11-22-11" distal radius articular frame (11.5 mm radial height, 22 deg radial
 *    inclination, 11 deg volar tilt, 1.68:1 ovoid wrist cross-section)
 *  - Eccentric joint pivots (42% down from dorsal cortex toward palmar face)
 *  - Independent skewed-axis CMC1 thumb gimbal with automatic pronation coupling
 *  - Hourglass trapezoidal shafts with apex-dorsal CORA camber, eccentric MCP cam
 *    heads, asymmetric bicondylar PIP/DIP trochleas, trowel-shaped DP ungual tufts,
 *    dual palmar thumb sesamoids, and 1.2 mm hyaline cartilage gaps.
 *
 * Units: centimeters (1 scene unit = 10 mm; S = 0.1 mm -> cm).
 * Coordinate system (right hand, palm facing +Z, fingers pointing +Y):
 *   +X = radial (thumb), -X = ulnar (pinky)
 *   +Y = distal (fingertips), -Y = proximal (forearm)
 *   +Z = palmar/volar, -Z = dorsal
 */

import type { FingerName, Vec3 } from './anatomy';

/** Master scale constant: adult male reference hand length = 193 mm (19.3 cm). */
export const HAND_LEN_MM = 193.0;
export const MM_TO_SCENE = 0.1; // 10 mm = 1 scene unit (cm)

/** Distal fingertip soft-tissue pulp overhang beyond mineralized ungual tuft. */
export const PULP_TIP_OFFSET_MM: Record<FingerName, number> = {
  thumb: 4.3,
  index: 3.8,
  middle: 3.9,
  ring: 3.6,
  pinky: 3.2,
};

/** Hyaline articular cartilage joint spacing between opposing bone meshes. */
export const CARTILAGE_GAP_MM = 1.25;

/** Table 1.1: Exact Buryanov & Kotiuk (2010) segment ratios (DP = 1.0) & mm values. */
export interface DigitMorphometry {
  name: FingerName;
  ray: 1 | 2 | 3 | 4 | 5;
  dpMm: number;
  mpMm: number; // 0 for thumb
  ppMm: number;
  mcMm: number;
  ratios: { dp: 1.0; mp: number; pp: number; mc: number };
  breadthScale: number; // Middle = 1.00 reference
  /** Transverse metacarpal fan divergence angle (deg): + radial, - ulnar. */
  fanDeg: number;
  /** MCP Y offset relative to Middle MCP apex (mm). */
  mcpDropYmm: number;
  /** Palmar web-to-MCP distal offset (mm; 15-25% of finger length). */
  webOffsetDistalMm: number;
  /** Asymmetric condyle bias: >0 larger ulnar condyle (II/III), <0 radial (IV/V). */
  ulnarCondyleBias: number;
}

export const DIGIT_MORPHOMETRY: Record<FingerName, DigitMorphometry> = {
  thumb: {
    name: 'thumb',
    ray: 1,
    dpMm: 19.9,
    mpMm: 0,
    ppMm: 29.9,
    mcMm: 43.1, // Exact MC1 ~= PP3 identity!
    ratios: { dp: 1.0, mp: 0, pp: 1.5, mc: 2.1 },
    breadthScale: 1.20,
    fanDeg: 35.0,
    mcpDropYmm: -43.0,
    webOffsetDistalMm: 0,
    ulnarCondyleBias: 0.0,
  },
  index: {
    name: 'index',
    ray: 2,
    dpMm: 15.8,
    mpMm: 22.1,
    ppMm: 39.5,
    mcMm: 67.9, // MC2 > MC3 paradox
    ratios: { dp: 1.0, mp: 1.4, pp: 2.5, mc: 4.3 },
    breadthScale: 0.96,
    fanDeg: 6.5,
    mcpDropYmm: -3.0, // -2 to -4 mm
    webOffsetDistalMm: 16.5,
    ulnarCondyleBias: 0.14,
  },
  middle: {
    name: 'middle',
    ray: 3,
    dpMm: 16.6,
    mpMm: 24.9,
    ppMm: 43.1, // Matches MC1 ~= 43.1 mm
    mcMm: 64.0,
    ratios: { dp: 1.0, mp: 1.5, pp: 2.6, mc: 3.7 },
    breadthScale: 1.0,
    fanDeg: 0.0,
    mcpDropYmm: 0.0, // Apex
    webOffsetDistalMm: 17.5,
    ulnarCondyleBias: 0.10,
  },
  ring: {
    name: 'ring',
    ray: 4,
    dpMm: 16.4,
    mpMm: 24.6,
    ppMm: 39.4,
    mcMm: 57.5,
    ratios: { dp: 1.0, mp: 1.5, pp: 2.4, mc: 3.4 },
    breadthScale: 0.92,
    fanDeg: -6.0,
    mcpDropYmm: -6.5, // -5 to -8 mm
    webOffsetDistalMm: 16.8,
    ulnarCondyleBias: -0.10,
  },
  pinky: {
    name: 'pinky',
    ray: 5,
    dpMm: 15.3,
    mpMm: 16.8,
    ppMm: 32.1,
    mcMm: 52.5,
    ratios: { dp: 1.0, mp: 1.1, pp: 2.1, mc: 3.4 },
    breadthScale: 0.77,
    fanDeg: -12.5,
    mcpDropYmm: -15.0, // -13 to -17 mm steep diagonal knuckle arc!
    webOffsetDistalMm: 14.8,
    ulnarCondyleBias: -0.14,
  },
};

/** Distal taper law inside any digit II-V. */
export const PIP_WIDTH_RATIO = 0.87;
export const DIP_WIDTH_RATIO = 0.80;

/** Distal radius "11-22-11" orthopedic frame & ovoid wrist aspect. */
export const WRIST_FRAME = {
  /** Radial styloid projects ~11.5 mm further distally than ulnar head. */
  radialHeightMm: 11.5,
  /** Coronal PA radial inclination (~22 deg). */
  radialInclinationDeg: 22.0,
  /** Sagittal palmar/volar tilt (~11 deg). */
  volarTiltDeg: 11.0,
  /** Radioulnar width / dorsovolar depth ratio (~1.68). */
  widthMm: 58.0,
  depthMm: 34.5,
  aspectRatio: 58.0 / 34.5,
};

/** Asymmetric dorsal transverse arch constants (scene units cm, u in [-1,+1]). */
export const PALM_ARCH = {
  /** Proximal carpal trough lift at trapezium & pisiform heels (cm). */
  carpalTroughLiftCm: 0.42,
  /** Distal transverse arch dorsal drop: radial vs ulnar (a_uln ~= 2.2 * a_rad). */
  distalRadialDropCm: 0.24,
  distalUlnarDropCm: 0.54,
  /** Longitudinal palmar concavity / dorsal convexity amplitude (cm). */
  longitudinalArchCm: 0.22,
};

/**
 * Evaluate the asymmetric distal dorsal arch Z offset at normalized palm width u.
 *   u = +1 -> radial edge (thumb/index side, +X)
 *   u =  0 -> middle metacarpal apex (MC3)
 *   u = -1 -> ulnar edge (pinky side, -X, drops ~2.2x steeper palmarly!)
 */
export function evaluateDistalArchZ(u: number): number {
  const uc = Math.max(-1.2, Math.min(1.2, u));
  // Dorsal is -Z, palmar is +Z -> dropping palmarly adds +Z!
  if (uc >= 0) {
    return PALM_ARCH.distalRadialDropCm * uc * uc;
  }
  return PALM_ARCH.distalUlnarDropCm * uc * uc;
}

/**
 * Evaluate the longitudinal palmar arch Z offset along normalized palm length v in [0, 1].
 * Subtle dorsal convexity / palmar concavity (apex near mid-metacarpus).
 */
export function evaluateLongitudinalArchZ(v: number): number {
  const vc = Math.max(0, Math.min(1, v));
  return -PALM_ARCH.longitudinalArchCm * Math.sin(vc * Math.PI);
}

/**
 * Key carpal & skeletal anchor landmarks in rest pose (cm, right hand).
 * Notice:
 *  - Scaphoid tubercle sits at palmar-radial wrist heel (convergence target for Fist!).
 *  - Pisiform sits at palmar-ulnar wrist heel (hypothenar origin).
 *  - Trapezium sits palmar-radial, launching MC1 ~1.35 cm forward of MC2-MC5 plane.
 *  - Lister's tubercle sits 1/3 inward from radial dorsal rim (EPL pulley corner!).
 */
export const CARPAL_LANDMARKS = {
  capitate: { x: 0.20, y: 1.85, z: -0.10 },
  scaphoidTubercle: { x: 1.65, y: 0.95, z: 0.88 },
  lunate: { x: 0.15, y: 0.55, z: -0.18 },
  triquetrum: { x: -1.18, y: 0.62, z: -0.12 },
  pisiform: { x: -1.96, y: 0.72, z: 0.96 },
  trapezium: { x: 1.92, y: 1.62, z: 0.98 },
  trapezoid: { x: 1.18, y: 2.02, z: -0.02 },
  hamate: { x: -1.12, y: 1.98, z: 0.22 },
  hamateHook: { x: -1.28, y: 1.72, z: 1.02 },
  radialStyloid: { x: 2.74, y: 0.78, z: -0.10 },
  ulnarHead: { x: -2.52, y: -0.22, z: -0.58 },
  ulnarStyloid: { x: -2.76, y: -0.36, z: -0.38 },
  listersTubercle: { x: 1.02, y: 0.12, z: -1.28 },
};

/** Dual thumb sesamoids hugging the palmar rim of MCP1. */
export const THUMB_SESAMOIDS = {
  radial: { offset: { x: 0.34, y: -0.12, z: 0.52 }, radiusCm: 0.25 },
  ulnar: { offset: { x: -0.32, y: -0.16, z: 0.48 }, radiusCm: 0.23 },
};

/**
 * Skewed-axis CMC1 automatic pronation coupling law (Hollister / Cooney):
 * Bringing the thumb from radial rest (opposition=0) across toward index/pinky
 * (opposition=1) automatically twists the thumbnail outward 52 deg -> 88 deg.
 */
export const THUMB_PRONATION_REST_DEG = 52.0;
export const THUMB_PRONATION_MAX_DEG = 88.0;

export function computeThumbAutoPronationDeg(oppositionFactor: number): number {
  const f = Math.max(0, Math.min(1, oppositionFactor));
  // Gentle S-curve modeling skewed non-orthogonal torus glide
  const s = f * f * (3 - 2 * f);
  return THUMB_PRONATION_REST_DEG + (THUMB_PRONATION_MAX_DEG - THUMB_PRONATION_REST_DEG) * s;
}

/**
 * Eccentric pivot placement inside a distal articular head (Ch 1.4):
 * True hinge center sits s ~= 0.89 lengthwise and 42% down from dorsal cortex.
 */
export function computeEccentricPivotOffset(dorsalDepthCm: number): number {
  // Returns shift toward palmar (+Z) from bone centerline (centerline is 0.50).
  // 0.42 from dorsal -> +0.08 * totalDepth palmar, wait: relative to mid-height = 0.08 * depth
  return dorsalDepthCm * (0.5 - 0.42);
}

/**
 * Parameterized anatomical cross-section bone mesh generator (Ch 1.4 & 1.5).
 * Builds an hourglass trapezoidal bone shaft with:
 *  - Flared proximal base (s=0), narrow waist (s=0.5, ~70% of condyle width)
 *  - Mid-shaft apex-dorsal CORA angulation (~2.5 deg camber on metacarpals)
 *  - Eccentric MCP cam head (palmar half ~18% wider than dorsal half) OR
 *    twin-lobe asymmetric bicondylar PIP/DIP trochlea (groove deepening palmarly)
 *  - Optional 3-zone trowel-shaped distal phalanx (flared base -> pinched flat neck ->
 *    crescent horseshoe ungual tuberosity!)
 * Output is pure typed arrays (zero Three.js imports) so geometry invariants are unit-testable.
 */
export interface BoneMeshSpec {
  length: number;
  wBase: number;
  wShaft: number;
  wHead: number;
  kind: 'metacarpal' | 'phalanx' | 'distal';
  ulnarBias?: number;
  rings?: number;
  radialSegs?: number;
  coraDeg?: number;
}

export interface PureMeshData {
  positions: Float32Array;
  indices: Uint32Array;
}

export function buildPhalanxOrMCMesh(spec: BoneMeshSpec): PureMeshData {
  const rings = spec.rings ?? 18;
  const segs = spec.radialSegs ?? 18;
  const { length, wBase, wShaft, wHead, kind } = spec;
  const ulnarBias = spec.ulnarBias ?? 0;
  const coraRad = ((spec.coraDeg ?? (kind === 'metacarpal' ? 2.6 : 0.8)) * Math.PI) / 180;
  const coraAmp = Math.tan(coraRad) * length * 0.25;

  const positions: number[] = [];
  const indices: number[] = [];

  for (let r = 0; r <= rings; r++) {
    const s = r / rings; // 0 = proximal base, 1 = distal head/tuft
    const y = s * length;

    // 1. Longitudinal silhouette profile (half-width rx, half-depth rz)
    let rx = wShaft * 0.5;
    let rz = wShaft * 0.42;

    if (kind === 'distal') {
      // 3-zone trowel distal phalanx: broad triangular base -> pinched flat neck -> horseshoe tuft
      const baseFlare = Math.exp(-Math.pow(s / 0.20, 2));
      const neckPinch = Math.exp(-Math.pow((s - 0.46) / 0.20, 2));
      const tuftFlare = Math.exp(-Math.pow((s - 0.88) / 0.16, 2));
      const tipCap = s > 0.94 ? Math.sqrt(Math.max(0.06, 1 - Math.pow((s - 0.94) / 0.06, 2))) : 1.0;

      const halfBase = wBase * 0.5;
      const halfNeck = wBase * 0.29;
      const halfTuft = halfNeck * 2.0 * 1.18 * 0.5; // ~1.18x neck width horseshoe!
      rx = (halfBase * 0.72 + baseFlare * (halfBase * 0.34) - neckPinch * (halfBase * 0.22) + tuftFlare * (halfTuft * 0.36)) * tipCap;
      // Dorsovolarly flattened neck & spade tip (~0.62x height/width)
      rz = rx * (0.68 - 0.16 * s) * (s > 0.90 ? tipCap : 1.0);
    } else {
      // Hourglass beam profile (Euler-Bernoulli bending optimization)
      const baseFlare = Math.exp(-Math.pow(s / 0.17, 2)) * (wBase - wShaft) * 0.5;
      const headFlare = Math.exp(-Math.pow((1 - s) / 0.21, 2)) * (wHead - wShaft) * 0.5;
      const cap = s < 0.04
        ? Math.sqrt(Math.max(0.18, s / 0.04))
        : s > 0.95
          ? Math.sqrt(Math.max(0.18, (1 - s) / 0.05))
          : 1.0;
      rx = (wShaft * 0.5 + baseFlare + headFlare) * cap;
      rz = (wShaft * 0.44 + baseFlare * 0.78 + headFlare * 0.92) * cap;
    }

    // Subtle mid-shaft apex-dorsal CORA angulation (dorsal = -Z)
    const coraZ = -coraAmp * (1 - Math.abs(s - 0.52) / 0.52);

    // 2. Superellipse trapezoidal cross-section + condylar sculpting
    const headMask = Math.max(0, Math.min(1, (s - 0.74) / 0.20));
    const shaftMask = Math.exp(-Math.pow((s - 0.48) / 0.24, 2));

    for (let c = 0; c <= segs; c++) {
      const theta = (c / segs) * Math.PI * 2;
      const cosT = Math.cos(theta); // +X radial, -X ulnar
      const sinT = Math.sin(theta); // +Z palmar, -Z dorsal

      // Superellipse exponent: flatter dorsal table (n~=2.8), slightly narrower palmar face
      const nExp = sinT < 0 ? 2.75 : 2.15;
      const sx = Math.sign(cosT) * Math.pow(Math.abs(cosT), 2 / nExp);
      const sz = Math.sign(sinT) * Math.pow(Math.abs(sinT), 2 / nExp);

      let lx = sx * rx;
      let lz = sz * rz;

      // Trapezoidal palmar narrowing on shaft (cradles flexor tendons)
      if (sinT > 0) {
        lx *= 1.0 - 0.14 * shaftMask * sinT;
      }

      // Scalloped lateral shaft flanks for interosseous muscle attachment
      lx *= 1.0 - 0.08 * shaftMask * Math.abs(cosT) * Math.abs(cosT);

      if (kind === 'metacarpal' && headMask > 0) {
        // Eccentric MCP cam head: palmar half ~18% wider than dorsal half!
        const camWiden = sinT > 0 ? 1.0 + 0.18 * headMask * sinT : 1.0 - 0.04 * headMask * (-sinT);
        lx *= camWiden;
        // Dorsolateral collateral ligament tubercles around s ~= 0.80
        const tubMask = Math.exp(-Math.pow((s - 0.80) / 0.07, 2));
        lx *= 1.0 + 0.10 * tubMask * Math.abs(cosT) * Math.max(0, -sinT + 0.3);
        // Shift head slightly palmar for eccentric dorsal-ridge projection
        lz += 0.04 * headMask * rz;
      } else if (kind === 'phalanx' && headMask > 0) {
        // Twin-lobe bicondylar PIP/DIP trochlea: central groove deepens palmarly!
        const twinLobe = 1.0 + 0.12 * headMask * Math.cos(2 * theta);
        const grooveDepth = headMask * Math.exp(-Math.pow(cosT / 0.34, 2)) * (0.10 + 0.16 * Math.max(0, sinT));
        const asym = 1.0 + ulnarBias * headMask * (-cosT); // -cosT = ulnar side (-X)
        lx *= twinLobe * asym;
        lz *= 1.0 - grooveDepth;
      } else if (kind === 'distal') {
        // Flatten dorsal face slightly as rigid backing plate for nail bed
        if (sinT < 0 && s > 0.35) {
          lz *= 0.82;
        }
        // Slight crescent horseshoe rim flare at tuft tip
        if (s > 0.72) {
          lx *= 1.0 + 0.10 * Math.abs(cosT) * ((s - 0.72) / 0.28);
        }
      }

      positions.push(lx, y, lz + coraZ);
    }
  }

  // Triangulate cylindrical grid
  const stride = segs + 1;
  for (let r = 0; r < rings; r++) {
    for (let c = 0; c < segs; c++) {
      const a = r * stride + c;
      const b = a + 1;
      const d = (r + 1) * stride + c;
      const e = d + 1;
      indices.push(a, b, d, b, e, d);
    }
  }

  // Cap proximal & distal ends at ring centroids
  const baseCenterIdx = positions.length / 3;
  positions.push(0, 0, -coraAmp * (1 - 0.52 / 0.52));
  for (let c = 0; c < segs; c++) {
    indices.push(baseCenterIdx, c + 1, c);
  }
  const topRingStart = rings * stride;
  const topCenterIdx = positions.length / 3;
  positions.push(0, length, -coraAmp * (1 - Math.abs(1 - 0.52) / 0.52));
  for (let c = 0; c < segs; c++) {
    indices.push(topCenterIdx, topRingStart + c, topRingStart + c + 1);
  }

  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
  };
}
