/**
 * Chapter 4: Vascular & Neural Topography
 * Pure, DOM-free biophysical vascular graph & hemodynamic laws:
 *  - Directed Acyclic Graph (DAG) of superficial dorsal hand veins
 *    (DMV 1-4 -> DVA -> Cephalic crossing anatomical snuffbox + Basilic wrapping ulnar head)
 *  - Murray's Law caliber propagation: r_parent = (sum(r_child^2.85))^(1/2.85)
 *  - Bicuspid valve sinus nodules (subtle +16-22% swell just distal to branch merges)
 *  - Shykoff (2001) arctangent hydrostatic compliance curve (dP = rho * g * h ~= 0.776 mmHg/cm)
 *  - Kienle et al. (1996) depth-dependent Beer-Lambert red-channel attenuation model
 *  - Sucquet-Hoyer glomus shunt distribution (100/cm^2 nail bed, 75/cm^2 pulp, 0 forearm)
 */

import type { Vec3 } from './anatomy';
import { evalCatmullRom2D, smax2 } from './geometryMath';

/** Murray's Law optimal exponent measured in living superficial veins (ideal laminar = 3.0). */
export const MURRAY_EXPONENT = 2.85;

/** Volume II Ch 1.7: Boussinesq half-space spreading ratio & gentle height/width envelope. */
export const VEIN_SIGMA_MULTIPLIER = 2.1;
export const VEIN_HEIGHT_TO_SIGMA_MIN = 0.18;
export const VEIN_HEIGHT_TO_SIGMA_MAX = 0.28;
export const VEIN_HEIGHT_TO_SIGMA_NEUTRAL = 0.23;

/** Compute parent vessel radius from confluent child radii via Murray's Law. */
export function computeMurrayParentRadius(
  childRadii: readonly number[],
  exponent = MURRAY_EXPONENT,
): number {
  let sum = 0;
  for (const r of childRadii) {
    if (r > 0) sum += Math.pow(r, exponent);
  }
  return sum > 0 ? Math.pow(sum, 1 / exponent) : 0;
}

/**
 * Hydrostatic pressure difference for vertical height offset relative to heart level.
 *   dP = rho * g * h  (rho = 1055 kg/m^3, g = 9.81 m/s^2)  ~= 0.776 mmHg/cm
 */
export function computeHydrostaticMmHg(dropBelowHeartCm: number): number {
  return 1055 * 9.81 * (dropBelowHeartCm * 0.01) / 133.322;
}

/**
 * Shykoff et al. (2001) arctangent venous distention curve:
 *   D(P_tm) / D_max = 0.5 + (1/pi) * atan((P_tm - P50) / s)
 * Returns normalized diameter factor in [0, 1].
 */
export function computeShykoffDistention(
  transmuralMmHg: number,
  temperatureNorm = 0.5, // 0 = cold vasoconstriction (shifts P50 right), 1 = warm
): number {
  const p50 = 26.0 - temperatureNorm * 14.0; // Cold collapses veins; warmth opens them
  const s = 10.5;
  const raw = 0.5 + Math.atan((transmuralMmHg - p50) / s) / Math.PI;
  return Math.max(0.05, Math.min(1.0, raw));
}

export interface VeinNode {
  id: string;
  x: number;
  y: number;
  z: number; // Nominal dorsal surface depth (updated smoothly by SDF evaluation)
  radiusCm: number; // Computed bottom-up via Murray's Law
  depthFactor: number; // 0 = very shallow prominent, 1 = deep/faint
  children: string[]; // Upstream (distal) tributary nodes feeding into this node
  hasValveSinus?: boolean; // Bicuspid valve sinus nodule just distal to confluence
}

export interface VeinSegment {
  id: string;
  from: VeinNode; // distal (upstream)
  to: VeinNode; // proximal (downstream)
  rFrom: number;
  rTo: number;
  depthFrom: number;
  depthTo: number;
  hasValveSinus: boolean;
  /** Pre-sampled cubic Catmull-Rom organic meander polyline points (3–5 ctrl pts -> smooth arc). */
  samples: Array<{ x: number; y: number; t: number }>;
  bounds: { minX: number; maxX: number; minY: number; maxY: number };
}

function buildCatmullSamples(
  ctrl: Array<[number, number]>,
  subdivsPerSpan = 4,
): Array<{ x: number; y: number; t: number }> {
  const n = ctrl.length;
  const out: Array<{ x: number; y: number; t: number }> = [];
  const totalSpans = n - 1;
  for (let i = 0; i < totalSpans; i++) {
    const p1 = ctrl[i];
    const p2 = ctrl[i + 1];
    const p0 = i > 0 ? ctrl[i - 1] : [2 * p1[0] - p2[0], 2 * p1[1] - p2[1]];
    const p3 = i + 2 < n ? ctrl[i + 2] : [2 * p2[0] - p1[0], 2 * p2[1] - p1[1]];
    const steps = i === totalSpans - 1 ? subdivsPerSpan : subdivsPerSpan;
    for (let s = 0; s < steps; s++) {
      const localT = s / subdivsPerSpan;
      const [x, y] = evalCatmullRom2D(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1], localT);
      out.push({ x, y, t: (i + localT) / totalSpans });
    }
  }
  out.push({ x: ctrl[n - 1][0], y: ctrl[n - 1][1], t: 1 });
  return out;
}

/**
 * Build the anatomical right-hand dorsal superficial venous DAG (440-hand morphometry):
 *  - Terminal distal dorsal metacarpal veins (DMVs) sit INSIDE inter-metacarpal valleys
 *  - Every segment uses a softly meandering 3–5 control-point cubic Catmull–Rom spline
 *  - Cephalic root sweeps past radial styloid over the roof of the anatomical snuffbox
 *  - Basilic root wraps ulnarly past the broad dorsal-ulnar head
 *  - ZERO central palmar veins!
 */
function buildDorsalVeinDAG(): { nodes: Record<string, VeinNode>; segments: VeinSegment[] } {
  const rawNodes: Omit<VeinNode, 'radiusCm'>[] = [
    // Terminal distal inter-metacarpal tributaries (MCP valley level)
    { id: 't_web1_rad', x: 3.15, y: 5.55, z: -0.62, depthFactor: 0.72, children: [] },
    { id: 't_dmv1', x: 2.04, y: 7.42, z: -1.04, depthFactor: 0.62, children: [] },
    { id: 't_dmv2', x: 1.56, y: 8.12, z: -1.24, depthFactor: 0.64, children: [] },
    { id: 't_dmv3', x: -0.34, y: 8.18, z: -1.30, depthFactor: 0.62, children: [] },
    { id: 't_dmv4', x: -2.18, y: 7.36, z: -1.10, depthFactor: 0.68, children: [] },

    // Mid-dorsal confluences (nested between EDC tendon crests inside DI1-DI4 gutters)
    { id: 'm_dmv12', x: 1.46, y: 5.38, z: -1.24, depthFactor: 0.34, children: ['t_dmv1', 't_dmv2'], hasValveSinus: true },
    { id: 'm_dmv3_mid', x: -0.36, y: 5.72, z: -1.34, depthFactor: 0.38, children: ['t_dmv3'] },
    { id: 'm_dmv4_mid', x: -1.84, y: 5.06, z: -1.18, depthFactor: 0.42, children: ['t_dmv4'], hasValveSinus: true },

    // Dorsal Venous Arch (DVA) asymmetric organic bridge
    { id: 'dva_rad', x: 1.24, y: 3.18, z: -1.28, depthFactor: 0.22, children: ['m_dmv12', 't_web1_rad'], hasValveSinus: true },
    { id: 'dva_mid', x: -0.22, y: 3.68, z: -1.36, depthFactor: 0.26, children: ['m_dmv3_mid'], hasValveSinus: true },
    { id: 'dva_uln', x: -1.52, y: 2.86, z: -1.24, depthFactor: 0.28, children: ['m_dmv4_mid', 'dva_mid'] },

    // Proximal radial Cephalic highway curving softly across the snuffbox plane
    { id: 'ceph_snuff', x: 2.18, y: 1.45, z: -1.06, depthFactor: 0.18, children: ['dva_rad'] },
    { id: 'ceph_wrist', x: 2.50, y: -0.72, z: -0.82, depthFactor: 0.22, children: ['ceph_snuff'], hasValveSinus: true },
    { id: 'ceph_forearm', x: 2.38, y: -3.95, z: -0.78, depthFactor: 0.36, children: ['ceph_wrist'] },

    // Proximal ulnar Basilic highway wrapping smoothly past the broad ulnar head
    { id: 'bas_wrist', x: -2.02, y: 0.18, z: -1.02, depthFactor: 0.24, children: ['dva_uln'], hasValveSinus: true },
    { id: 'bas_forearm', x: -2.28, y: -3.85, z: -0.82, depthFactor: 0.42, children: ['bas_wrist'] },
  ];

  // Base terminal radii in cm (0.68 - 0.86 mm)
  const leafRadii: Record<string, number> = {
    t_web1_rad: 0.068,
    t_dmv1: 0.082,
    t_dmv2: 0.086,
    t_dmv3: 0.084,
    t_dmv4: 0.072,
  };

  const nodes: Record<string, VeinNode> = {};
  for (const rn of rawNodes) {
    nodes[rn.id] = { ...rn, radiusCm: leafRadii[rn.id] ?? 0 };
  }

  // Bottom-up Murray's Law propagation with memoization
  const resolveRadius = (id: string): number => {
    const n = nodes[id];
    if (n.radiusCm > 0) return n.radiusCm;
    const childRs = n.children.map((cid) => resolveRadius(cid));
    n.radiusCm = computeMurrayParentRadius(childRs, MURRAY_EXPONENT);
    return n.radiusCm;
  };
  for (const id of Object.keys(nodes)) {
    resolveRadius(id);
  }

  // Organic 3–5 control-point meander offsets in perpendicular normal direction
  // (gentle S-curves so no vessel reads as an angular straight pipe!)
  const meanderProfiles: Record<string, number[]> = {
    't_dmv1->m_dmv12': [-0.18, 0.14],
    't_dmv2->m_dmv12': [0.22, -0.10, 0.06],
    'm_dmv12->dva_rad': [-0.24, 0.16, -0.06],
    't_web1_rad->dva_rad': [0.16, -0.14],
    't_dmv3->m_dmv3_mid': [0.20, -0.14, 0.08],
    'm_dmv3_mid->dva_mid': [-0.26, 0.14],
    'dva_mid->dva_uln': [-0.18, 0.22, -0.08],
    'dva_rad->ceph_snuff': [0.30, 0.12, -0.10],
    'ceph_snuff->ceph_wrist': [0.18, -0.12, 0.06],
    'ceph_wrist->ceph_forearm': [-0.14, 0.12],
    'm_dmv4_mid->dva_uln': [0.20, -0.12],
    't_dmv4->m_dmv4_mid': [-0.14, 0.12],
    'dva_uln->bas_wrist': [-0.22, 0.14, -0.08],
    'bas_wrist->bas_forearm': [0.14, -0.10],
  };

  const segments: VeinSegment[] = [];
  for (const to of Object.values(nodes)) {
    for (const cid of to.children) {
      const from = nodes[cid];
      const key = `${cid}->${to.id}`;
      const offsets = meanderProfiles[key] ?? [0.10, -0.08];
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;

      const ctrl: Array<[number, number]> = [[from.x, from.y]];
      for (let i = 0; i < offsets.length; i++) {
        const u = (i + 1) / (offsets.length + 1);
        ctrl.push([
          from.x + dx * u + nx * offsets[i],
          from.y + dy * u + ny * offsets[i],
        ]);
      }
      ctrl.push([to.x, to.y]);

      const samples = buildCatmullSamples(ctrl, 4);
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const s of samples) {
        if (s.x < minX) minX = s.x;
        if (s.x > maxX) maxX = s.x;
        if (s.y < minY) minY = s.y;
        if (s.y > maxY) maxY = s.y;
      }
      const pad = Math.max(from.radiusCm, to.radiusCm) * VEIN_SIGMA_MULTIPLIER * 3.2 + 0.35;
      segments.push({
        id: key,
        from,
        to,
        rFrom: from.radiusCm,
        rTo: to.radiusCm,
        depthFrom: from.depthFactor,
        depthTo: to.depthFactor,
        hasValveSinus: Boolean(to.hasValveSinus),
        samples,
        bounds: { minX: minX - pad, maxX: maxX + pad, minY: minY - pad, maxY: maxY + pad },
      });
    }
  }

  return { nodes, segments };
}

export const DORSAL_VEIN_DAG = buildDorsalVeinDAG();

/**
 * Evaluate smooth 2D Boussinesq half-space Gaussian profile over the Catmull-Rom
 * dorsal venous DAG at rest coordinates (x, y).
 *  - sigma_vein = 2.1 * r_vein (wide gentle subcutaneous spreading, never caulking pipes!)
 *  - resting H/sigma in [0.18, 0.28] (~0.55 - 0.95 mm neutral relief)
 *  - branches merged with cubic C² smax2(hA, hB, k = 1.6 * r_merge) (zero fork spikes!)
 */
export interface VeinSample {
  /** Soft Gaussian elevation height (cm) before engorgement scaling. */
  heightCm: number;
  /** 0..1 soft optical weight (already blurred at >= 2.5 * r_vein!). */
  opticalWeight: number;
  /** Interpolated lumen caliber (cm). */
  caliberCm: number;
  /** 0..1 valve sinus pearl nodule highlight just distal to confluence. */
  valveBump: number;
}

function evalPolylineSeg(
  px: number,
  py: number,
  samples: Array<{ x: number; y: number; t: number }>,
): { dist: number; t: number } {
  let bestD2 = Infinity;
  let bestT = 0;
  for (let i = 1; i < samples.length; i++) {
    const a = samples[i - 1];
    const b = samples[i];
    const ex = b.x - a.x;
    const ey = b.y - a.y;
    const el2 = ex * ex + ey * ey || 1e-6;
    const u = Math.max(0, Math.min(1, ((px - a.x) * ex + (py - a.y) * ey) / el2));
    const dx = px - (a.x + ex * u);
    const dy = py - (a.y + ey * u);
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestT = a.t + (b.t - a.t) * u;
    }
  }
  return { dist: Math.sqrt(bestD2), t: bestT };
}

export function sampleDorsalVeinDAG(x: number, y: number): VeinSample {
  if (y < -4.5 || y > 8.9 || x < -3.5 || x > 3.9) {
    return { heightCm: 0, opticalWeight: 0, caliberCm: 0, valveBump: 0 };
  }

  let mergedHeight = 0;
  let mergedOptical = 0;
  let bestCaliber = 0;
  let bestSegH = 0;
  let bestValve = 0;

  for (const seg of DORSAL_VEIN_DAG.segments) {
    const b = seg.bounds;
    if (x < b.minX || x > b.maxX || y < b.minY || y > b.maxY) continue;

    const { dist, t } = evalPolylineSeg(x, y, seg.samples);

    const rBase = seg.rFrom + (seg.rTo - seg.rFrom) * t;
    // Subtle bicuspid valve sinus nodule just distal to confluence (t ~= 0.78)
    const valve = seg.hasValveSinus ? Math.exp(-Math.pow((t - 0.78) / 0.16, 2)) : 0;
    const r = rBase * (1 + 0.16 * valve);

    // Ch 1.7: Wide Boussinesq Gaussian cross-section (sigma = 2.1 * r)
    const sigma = r * VEIN_SIGMA_MULTIPLIER;
    const gauss = Math.exp(-(dist * dist) / (2 * sigma * sigma));

    // Softly blurred optical pigment envelope (>= 2.5 * r) so no painted brown edges!
    const sigmaOpt = r * 2.75;
    const gaussOpt = Math.exp(-(dist * dist) / (2 * sigmaOpt * sigmaOpt));

    const depth = seg.depthFrom + (seg.depthTo - seg.depthFrom) * t;
    const depthFade = 1.0 - depth * 0.54;

    // Neutral aspect H/sigma in [0.18, 0.28] (clamped gently by depthFade!)
    const hPeak = sigma * (VEIN_HEIGHT_TO_SIGMA_MIN + (VEIN_HEIGHT_TO_SIGMA_MAX - VEIN_HEIGHT_TO_SIGMA_MIN) * depthFade);
    const h = gauss * hPeak;
    const opt = gaussOpt * depthFade * (0.48 + 0.36 * (r / 0.14));

    // Merge branches via cubic C² smax2 with k = 1.6 * r_merge (eliminates Y-fork spikes!)
    const kMerge = Math.max(0.05, r * 1.6);
    if (h > 1e-4) {
      mergedHeight = mergedHeight > 1e-4 ? smax2(mergedHeight, h, kMerge * 0.42) : h;
    }
    if (opt > 1e-4) {
      mergedOptical = mergedOptical > 1e-4 ? smax2(mergedOptical, opt, 0.22) : opt;
    }

    if (h > bestSegH) {
      bestSegH = h;
      bestCaliber = r;
      bestValve = valve * gauss;
    }
  }

  return {
    heightCm: mergedHeight,
    opticalWeight: Math.min(1, mergedOptical),
    caliberCm: bestCaliber,
    valveBump: Math.min(1, bestValve),
  };
}

/**
 * Chapter 4.4: Sucquet-Hoyer glomus shunt densities (HREM 3D microscopy, 2024).
 * Measured per cm^2 of dermis.
 */
export const GLOMUS_DENSITY_PER_CM2 = {
  nailBed: 100,
  fingertipPad: 75,
  nailFold: 25,
  forearm: 0,
};

/**
 * Chapter 4.5: Simplified Kienle et al. (1996) Beer-Lambert red-channel attenuation.
 * Because dark maroon HHb absorbs heavily at ~660 nm red while Rayleigh/Mie collagen
 * scattering bounces ~450-490 nm blue straight back before reaching the vein,
 * subtracting the red photon deficit turns a dark-red tube dusky blue/teal-green!
 */
export function computeKienleVeinRgbMultiplier(
  opticalWeight: number,
  caliberCm: number,
  engorgement: number,
): [number, number, number] {
  const w = Math.max(0, Math.min(1, opticalWeight * (0.28 + 0.95 * engorgement)));
  const lumenPath = caliberCm * 10.0 * (0.65 + 0.70 * engorgement); // mm optical depth
  // Red channel (660 nm) strongly absorbed; green moderately; blue least!
  const attenR = Math.exp(-0.52 * lumenPath * w);
  const attenG = Math.exp(-0.22 * lumenPath * w);
  const attenB = Math.exp(-0.08 * lumenPath * w);
  return [attenR, attenG, attenB];
}
