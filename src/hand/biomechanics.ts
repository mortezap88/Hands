/**
 * Chapters 2 & 3: Pure Myology, Pulley, Continuum Mechanics & Buckling Physics
 * Zero DOM / Three.js dependencies so biomechanical laws are unit-testable.
 *
 * Implements:
 *  - Chapter 2: Constant-volume Hill-type muscle bulging (t = 1/sqrt(s)),
 *    7:1 thenar/hypothenar carpal roof coverage ratio, A2/A4 rigid pulley limits,
 *    juncturae tendinum (JT) ring-finger sympathetic drag, and 6 live pose drivers.
 *  - Chapter 3: J = 1 incompressible bulge (lambda_perp = lambda_c^-0.5),
 *    HGO exponential collagen locking energy, 2-time-constant Prony viscoelastic
 *    relaxation filter, Grayson dynamic chevron compliance, Young-Laplace fingertip
 *    turgor ratio, and Biot thin-plate buckling wrinkle contrast.
 */

import type { FingerName } from './anatomy';

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Ultrasound-verified distal carpal tunnel roof coverage (PMC 2021). */
export const TCL_COVERAGE_MM = {
  thenar: 11.9, // Sweeps deeply across >50% of TCL
  hypothenar: 1.7, // Tight ulnar wall (~7:1 asymmetry!)
  ratio: 11.9 / 1.7,
};

/** Cadaveric annular pulley dimensions (26 human cadaver hands, 2024). */
export const PULLEY_DIMENSIONS_MM = {
  A1: { length: 7.11, width: 5.1, thickness: 1.1 },
  A2: { length: 16.12, width: 6.25, thickness: 3.68 }, // #1 anti-bowstring anchor!
  A3: { length: 3.5, width: 4.8, thickness: 0.9 },
  A4: { length: 5.94, width: 4.98, thickness: 2.90 }, // #2 anti-bowstring anchor!
  A5: { length: 3.2, width: 4.2, thickness: 0.8 },
};

/**
 * Chapter 2.1: Constant-volume Hill-type radial belly bulge scale.
 * As origin-to-insertion chord length ratio s = L/L0 shortens, radial thickness
 * expands strictly inversely (t = 1/sqrt(s)) plus isometric pennation stiffening.
 */
export function computeConstantVolumeBulge(chordRatio: number, activation: number): number {
  const s = clamp(chordRatio, 0.72, 1.15);
  const a = clamp(activation, 0, 1);
  const volBulge = 1.0 / Math.sqrt(s);
  const isoPennation = 0.08 * a;
  return volBulge + isoPennation;
}

/**
 * Chapter 2.6: Landsmeer Model I/III radial outward pulley burst force.
 *   F_pulley = 2 * F_tendon * sin(phi / 2)
 */
export function computePulleyBurstForce(tendonForceN: number, deflectionRad: number): number {
  return 2.0 * Math.max(0, tendonForceN) * Math.sin(clamp(deflectionRad, 0, Math.PI) * 0.5);
}

/**
 * Chapter 3.3 Equation 1: Incompressible lateral expansion under vertical squash.
 *   J = lambda_perp^2 * lambda_c = 1  =>  lambda_perp = lambda_c^(-0.5)
 */
export function computeIncompressibleLateralStretch(compressionLambda: number): number {
  const lc = clamp(compressionLambda, 0.65, 1.08);
  return Math.pow(lc, -0.5);
}

/**
 * Chapter 3.3 Equation 3: Holzapfel-Gasser-Ogden (HGO) exponential fiber energy.
 * Strictly zero under compression (I4 <= 1, crimped wavy collagen buckles slack).
 */
export function evaluateHGOFiberEnergy(i4: number, k1 = 1.2, k2 = 4.5): number {
  if (i4 <= 1.0) return 0.0;
  const stretchExcess = i4 - 1.0;
  return (k1 / (2.0 * k2)) * (Math.exp(k2 * stretchExcess * stretchExcess) - 1.0);
}

/**
 * Chapter 3.3 Equation 4: Two-time-constant Prony viscoelastic relaxation state.
 * Fast interstitial fluid recoil (~0.06 s) + slow collagen matrix tail (~0.45 s).
 */
export interface PronyState {
  fast: number;
  slow: number;
  value: number;
}

export function createPronyState(initial = 0): PronyState {
  return { fast: initial, slow: initial, value: initial };
}

export function stepPronyState(
  state: PronyState,
  target: number,
  dt: number,
  wFast = 0.62,
  tauFast = 0.065,
  tauSlow = 0.42,
): number {
  const safeDt = Math.max(0, Math.min(0.1, dt));
  state.fast += (target - state.fast) * (1 - Math.exp(-safeDt / tauFast));
  state.slow += (target - state.slow) * (1 - Math.exp(-safeDt / tauSlow));
  state.value = state.fast * wFast + state.slow * (1 - wFast);
  return state.value;
}

/**
 * Chapter 3.2B: Grayson chevron compliance scaling with flexion angle (radians).
 * Straight (0 rad) => 0.15 (firm chevron locked taut);
 * Flexed (1.4+ rad) => 1.0 (softly conforming cushion).
 */
export function computeGraysonCompliance(flexRad: number): number {
  return 0.15 + 0.85 * smoothstep(0.05, 1.40, flexRad);
}

/**
 * Chapter 3.4: Hertzian contact ellipse radius a = sqrt(R * delta) under soft touch (< 1 N).
 */
export function computeHertzContactRadius(radiusCm: number, indentationCm: number): number {
  return Math.sqrt(Math.max(0, radiusCm) * Math.max(0, indentationCm));
}

/**
 * Chapter 3.5: Biot thin-plate buckling characteristic wrinkle wavelength.
 *   lambda_w = 2 * pi * h_s * (E_s / (3 * E_f))^(1/3)
 * Dorsal skin (h_s ~= 20 um) => ~0.8 mm pleats; Palmar SC (h_s ~= 220 um) => macro folds!
 */
export function computeBucklingWavelengthMm(
  epidermalThicknessMm: number,
  epidermalModulusMPa: number,
  foundationModulusMPa: number,
): number {
  const ratio = epidermalModulusMPa / Math.max(1e-4, 3.0 * foundationModulusMPa);
  return 2.0 * Math.PI * epidermalThicknessMm * Math.cbrt(ratio);
}

/**
 * Chapter 2.7: Continuous live biomechanical activation drivers computed from pose.
 * Filtered through Prony viscoelastic states for organic muscular settle.
 */
export interface BiomechanicalDrivers {
  /** 0..1 Thenar eminence contraction (opposition / OK / pinch / fist). */
  thenarAct: number;
  /** 0..1 First Dorsal Interosseous (FDI) almond bulge (key pinch / radial index abduct). */
  fdiAct: number;
  /** 0..1 EPL diagonal snuffbox tendon pop & hollowing (thumb extension / abduction). */
  eplAct: number;
  /** 0..1 Isolated Index EIP + EDC-II dorsal cord pop (Point gesture!). */
  eipPointAct: number;
  /** 0..1 Overall grip / fist intensity (hypothenar + Palmaris Brevis + wrist flexors). */
  gripAct: number;
  /** 0..1 Mean MCP flexion (drives extensor cord flattening & palmar crease deepening). */
  meanMcpFlex: number;
  /** 0..1 Mean PIP flexion (drives diamond plateau & dorsal pleat flattening). */
  meanPipFlex: number;
  /** 0..1 Finger splay / natatory ligament tension (Open / Peace wide spread). */
  natatoryTension: number;
  /** 0..1 Per-digit normalized MCP+PIP flexion [thumb, index, middle, ring, pinky]. */
  digitFlex: Record<FingerName, number>;
  /** 0..1 Per-digit dorsal pleat retention (1 = relaxed fine pleats, 0 = taut mirror-flat). */
  dorsalPleatFactor: number;
}

export interface JointPoseLite {
  thumb_cmc: { x: number; y: number; z: number };
  thumb_mcp: { x: number; y: number; z: number };
  thumb_ip: { x: number; y: number; z: number };
  index_mcp: { x: number; y: number; z: number };
  index_pip: { x: number; y: number; z: number };
  middle_mcp: { x: number; y: number; z: number };
  middle_pip: { x: number; y: number; z: number };
  ring_mcp: { x: number; y: number; z: number };
  ring_pip: { x: number; y: number; z: number };
  pinky_mcp: { x: number; y: number; z: number };
  pinky_pip: { x: number; y: number; z: number };
  wrist: { x: number; y: number; z: number };
}

export function evaluateRawDrivers(p: JointPoseLite): BiomechanicalDrivers {
  const thumbFlex = clamp((p.thumb_cmc.x + 0.1) / 0.65, 0, 1);
  const idxMcp = clamp(p.index_mcp.x / 1.32, 0, 1);
  const midMcp = clamp(p.middle_mcp.x / 1.36, 0, 1);
  const rngMcp = clamp(p.ring_mcp.x / 1.38, 0, 1);
  const pnkMcp = clamp(p.pinky_mcp.x / 1.38, 0, 1);

  const idxPip = clamp(p.index_pip.x / 1.48, 0, 1);
  const midPip = clamp(p.middle_pip.x / 1.50, 0, 1);
  const rngPip = clamp(p.ring_pip.x / 1.50, 0, 1);
  const pnkPip = clamp(p.pinky_pip.x / 1.48, 0, 1);

  const meanMcpFlex = (idxMcp + midMcp + rngMcp + pnkMcp) * 0.25;
  const meanPipFlex = (idxPip + midPip + rngPip + pnkPip) * 0.25;

  // Thenar swells whenever thumb opposes across palm or pinches
  const thenarAct = clamp(smoothstep(0.08, 0.55, p.thumb_cmc.x) * 0.85 + smoothstep(0.15, 0.6, p.thumb_cmc.y) * 0.25, 0, 1);

  // FDI almond mound surges during lateral key pinch (thumb near index) or radial index splay
  const idxAbduct = clamp(-p.index_mcp.z / 0.16, 0, 1);
  const pinchProx = smoothstep(0.25, 0.58, p.thumb_cmc.x) * smoothstep(0.15, 0.72, idxMcp);
  const fdiAct = clamp(pinchProx * 0.95 + idxAbduct * 0.42, 0, 1);

  // EPL diagonal ridge sharpens & snuffbox deepens on thumb extension/abduction
  const eplAct = clamp(smoothstep(0.28, -0.08, p.thumb_cmc.x) * 0.85 + smoothstep(0.12, -0.10, p.thumb_cmc.z) * 0.35, 0, 1);

  // Isolated index point pops EIP + EDC-II cords sharply
  const othersCurled = (midMcp + rngMcp + pnkMcp) / 3;
  const eipPointAct = clamp(smoothstep(0.28, -0.02, idxMcp) * smoothstep(0.25, 0.90, othersCurled), 0, 1);

  // Hard fist / cupping drives hypothenar bunch, Palmaris Brevis dimples & wrist flexor cords
  const gripAct = clamp(smoothstep(0.22, 0.95, meanMcpFlex * 0.55 + meanPipFlex * 0.45), 0, 1);

  // Natatory web leading-edge tautness grows when fingers splay wide apart
  const splaySum =
    Math.abs(p.index_mcp.z - p.middle_mcp.z) +
    Math.abs(p.middle_mcp.z - p.ring_mcp.z) +
    Math.abs(p.ring_mcp.z - p.pinky_mcp.z);
  const natatoryTension = clamp(smoothstep(0.06, 0.38, splaySum), 0, 1);

  // Dorsal knuckle pleats iron flat past 60 deg PIP/MCP flexion (Biot tensile flattening!)
  const dorsalPleatFactor = clamp(1.0 - smoothstep(0.18, 0.78, meanPipFlex * 0.65 + meanMcpFlex * 0.35), 0, 1);

  return {
    thenarAct,
    fdiAct,
    eplAct,
    eipPointAct,
    gripAct,
    meanMcpFlex,
    meanPipFlex,
    natatoryTension,
    digitFlex: {
      thumb: clamp(thumbFlex * 0.5 + (p.thumb_mcp.x / 0.9 + p.thumb_ip.x / 1.2) * 0.25, 0, 1),
      index: (idxMcp + idxPip) * 0.5,
      middle: (midMcp + midPip) * 0.5,
      ring: (rngMcp + rngPip) * 0.5,
      pinky: (pnkMcp + pnkPip) * 0.5,
    },
    dorsalPleatFactor,
  };
}

/**
 * Chapter 2.4B: Juncturae Tendinum (JT) sympathetic ring-finger coupling.
 * Because Type 2 (III<->IV) and Type 3r/y (IV<->V) JT slips tether the ring extensor
 * tendon straight to both neighbors, flexing/extending Ring mildly tugs Middle & Pinky.
 */
export function applyJuncturaeTendinumCoupling(
  ringFlexDelta: number,
): { middleDrag: number; pinkyDrag: number; indexDrag: number } {
  return {
    indexDrag: ringFlexDelta * 0.03, // Type 1 filamentous membrane (almost free!)
    middleDrag: ringFlexDelta * 0.14, // Type 2 defined diagonal band
    pinkyDrag: ringFlexDelta * 0.19, // Type 3r/y strongest slip (13x when EDC-V absent!)
  };
}
