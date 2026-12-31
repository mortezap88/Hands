/**
 * Volume II Chapters 2 & 3.4: Thumb Biomechanics, Sign-Corrected IP Flexion,
 * Quaternion Opposition Frames, DLS Contact IK & Full-Curl Finger Pose Tables.
 *
 * Pure DOM / Three.js-free module so FK, thumb flexion sign assertions, ROM clamps,
 * ORL coupling, and DLS Contact IK are 100% unit-testable.
 */

import {
  BONE_DEFS,
  BONE_INDEX_BY_ID,
  FINGER_SPECS,
  type BoneId,
  type FingerName,
  type Vec3,
} from './anatomy';
import { applyJuncturaeTendinumCoupling } from './biomechanics';
import { computeThumbAutoPronationDeg, THUMB_PRONATION_REST_DEG } from './osteology';

export type GestureId =
  | 'idle'
  | 'open'
  | 'wave'
  | 'fist'
  | 'pinch'
  | 'peace'
  | 'claw'
  | 'point';

export interface JointAngles {
  /** Flexion/extension around bone.flexAxis (positive ALWAYS curls toward palm/volar pad). */
  x: number;
  /** Axial pronation/supination twist around bone.twistAxis. */
  y: number;
  /** Abduction/adduction around bone.abductAxis. */
  z: number;
}

export type HandPoseMap = Record<BoneId, JointAngles>;

export interface FingerOverrides {
  enabled: boolean;
  thumb: number;
  index: number;
  middle: number;
  ring: number;
  pinky: number;
}

export interface GestureSpec {
  id: GestureId;
  label: string;
  pose: HandPoseMap;
}

export interface Quat {
  x: number;
  y: number;
  z: number;
  w: number;
}

export interface WorldBoneFrame {
  pos: Vec3;
  quat: Quat;
}

const DEG = Math.PI / 180;
const ZERO: JointAngles = { x: 0, y: 0, z: 0 };

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function makePose(overrides: Partial<Record<BoneId, Partial<JointAngles>>>): HandPoseMap {
  const out = {} as HandPoseMap;
  for (const b of BONE_DEFS) {
    const o = overrides[b.id];
    out[b.id] = {
      x: o?.x ?? ZERO.x,
      y: o?.y ?? ZERO.y,
      z: o?.z ?? ZERO.z,
    };
  }
  return out;
}

// ---------------------------------------------------------------------------
// Quaternion Primitives (Shared identically by kinematics, deformation, & scene)
// ---------------------------------------------------------------------------

export function quatFromAxisAngle(axis: Vec3, angle: number): Quat {
  const half = angle * 0.5;
  const s = Math.sin(half);
  return { x: axis.x * s, y: axis.y * s, z: axis.z * s, w: Math.cos(half) };
}

export function quatMul(a: Quat, b: Quat): Quat {
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

export function quatNormalize(q: Quat): Quat {
  const len = Math.hypot(q.x, q.y, q.z, q.w) || 1;
  return { x: q.x / len, y: q.y / len, z: q.z / len, w: q.w / len };
}

export function quatRotateVec(q: Quat, v: Vec3): Vec3 {
  const ix = q.w * v.x + q.y * v.z - q.z * v.y;
  const iy = q.w * v.y + q.z * v.x - q.x * v.z;
  const iz = q.w * v.z + q.x * v.y - q.y * v.x;
  const iw = -q.x * v.x - q.y * v.y - q.z * v.z;
  return {
    x: ix * q.w + iw * -q.x + iy * -q.z - iz * -q.y,
    y: iy * q.w + iw * -q.y + iz * -q.x - ix * -q.z,
    z: iz * q.w + iw * -q.z + ix * -q.y - iy * -q.x,
  };
}

/**
 * Vol II Ch 2.3: Gimbal-free local bone quaternion composition.
 * For `thumb_cmc`: q_palmarAbd ⊗ q_flexSweep ⊗ q_activePron with automatic coupling!
 * For all hinge/MCP joints: q_abduct ⊗ q_twist ⊗ q_flex.
 */
export function computeBoneLocalQuat(boneId: BoneId, a: JointAngles): Quat {
  const b = BONE_DEFS[BONE_INDEX_BY_ID[boneId]];
  const qFlex = quatFromAxisAngle(b.flexAxis, a.x);
  const qTwist = quatFromAxisAngle(b.twistAxis, a.y);
  const qAbduct = quatFromAxisAngle(b.abductAxis, a.z);
  if (boneId === 'thumb_cmc') {
    // Palmar abduction -> flexion sweep across palm -> active opposition pronation
    return quatNormalize(quatMul(qAbduct, quatMul(qFlex, qTwist)));
  }
  return quatNormalize(quatMul(qAbduct, quatMul(qTwist, qFlex)));
}

/**
 * Compute world-space position & orientation frame of every bone in BONE_DEFS.
 */
export function computeWorldBoneFrames(pose: HandPoseMap): WorldBoneFrame[] {
  const frames: WorldBoneFrame[] = new Array(BONE_DEFS.length);
  for (const b of BONE_DEFS) {
    const qLocal = computeBoneLocalQuat(b.id, pose[b.id]);
    if (b.parentIndex < 0) {
      frames[b.index] = { pos: { ...b.localOffset }, quat: qLocal };
    } else {
      const parent = frames[b.parentIndex];
      const rOff = quatRotateVec(parent.quat, b.localOffset);
      frames[b.index] = {
        pos: { x: parent.pos.x + rOff.x, y: parent.pos.y + rOff.y, z: parent.pos.z + rOff.z },
        quat: quatNormalize(quatMul(parent.quat, qLocal)),
      };
    }
  }
  return frames;
}

/**
 * Vol II Ch 2.1: Startup Thumb Flexion Sign-Guard Assertion!
 * Rotates a distal dummy point +0.1 rad around each thumb joint's flexAxis and verifies
 * dot(tipAfter - tipBefore, pulpNormal) > 0 (positive flexion ALWAYS moves toward pulp!).
 */
export interface ThumbSignGuardResult {
  boneId: BoneId;
  dotVal: number;
  passed: boolean;
}

export function validateThumbFlexionSigns(): ThumbSignGuardResult[] {
  const thumbSpec = FINGER_SPECS[0];
  const pulpRest: Vec3 = {
    x: -thumbSpec.nailDir.x,
    y: -thumbSpec.nailDir.y,
    z: -thumbSpec.nailDir.z,
  };
  const results: ThumbSignGuardResult[] = [];
  const basePose = makePose({});

  for (const boneId of ['thumb_cmc', 'thumb_mcp', 'thumb_ip'] as BoneId[]) {
    const testPose = makePose({});
    testPose[boneId].x = 0.1; // +0.1 rad flexion!
    const tip0 = computeFingertipPositions(basePose).thumb;
    const tip1 = computeFingertipPositions(testPose).thumb;
    const dx = tip1.x - tip0.x;
    const dy = tip1.y - tip0.y;
    const dz = tip1.z - tip0.z;
    const dLen = Math.hypot(dx, dy, dz) || 1;
    // Check movement projects positively along pulp normal (cmc sweeps across palm -X/+Z!)
    const refNormal: Vec3 =
      boneId === 'thumb_cmc'
        ? { x: -0.78, y: 0.0, z: 0.62 }
        : pulpRest;
    const dotVal = (dx * refNormal.x + dy * refNormal.y + dz * refNormal.z) / dLen;
    results.push({ boneId, dotVal, passed: dotVal > 0 });
  }
  return results;
}

// ---------------------------------------------------------------------------
// Vol II Ch 2.2 Table 2.1 — Hard Physiological Clamp Boxes
// ---------------------------------------------------------------------------

/**
 * Clamp any joint angle triple to strict anatomical Table 2.1 ranges (radians).
 *  - IP1_flex ∈ [-5°, +80°], ZERO twist, ZERO abduct
 *  - MCP1_flex ∈ [-5°, +60°], |MCP1_aa| ≤ 12° decaying toward 0° with flexion
 *  - CMC4/CMC5 palmar cupping [0°, 15°] / [0°, 30°]
 *  - Fingers II–V full Fist closure: MCP ≤ 102°, PIP ≤ 114°, DIP ≤ 78°
 */
export function clampJointROM(boneId: BoneId, a: JointAngles): JointAngles {
  if (boneId === 'forearm') return { x: 0, y: 0, z: 0 };
  if (boneId === 'wrist') {
    return { x: clamp(a.x, -0.70, 0.70), y: clamp(a.y, -0.55, 0.55), z: clamp(a.z, -0.45, 0.45) };
  }
  if (boneId === 'palm') {
    return { x: clamp(a.x, -0.10, 0.14), y: clamp(a.y, -0.05, 0.05), z: clamp(a.z, -0.05, 0.05) };
  }
  if (boneId === 'ring_cmc') {
    return { x: clamp(a.x, 0, 15 * DEG), y: 0, z: 0 };
  }
  if (boneId === 'pinky_cmc') {
    return { x: clamp(a.x, 0, 30 * DEG), y: 0, z: 0 };
  }
  if (boneId === 'thumb_cmc') {
    return {
      x: clamp(a.x, -28 * DEG, 58 * DEG),
      y: clamp(a.y, -22 * DEG, 64 * DEG),
      z: clamp(a.z, -24 * DEG, 64 * DEG),
    };
  }
  if (boneId === 'thumb_mcp') {
    const fx = clamp(a.x, -5 * DEG, 60 * DEG);
    // |MCP1_aa| <= 12° decaying smoothly toward 0° as MCP1 flexes toward 60°
    const aaMax = (12 * DEG) * (1.0 - 0.85 * clamp(fx / (60 * DEG), 0, 1));
    return { x: fx, y: 0, z: clamp(a.z, -aaMax, aaMax) };
  }
  if (boneId === 'thumb_ip') {
    // Hard Vol II Table 2.1 clamp: [-5°, +80°], ZERO axial twist, ZERO abduction!
    return { x: clamp(a.x, -5 * DEG, 80 * DEG), y: 0, z: 0 };
  }
  if (boneId.endsWith('_mcp')) {
    return { x: clamp(a.x, -12 * DEG, 102 * DEG), y: 0, z: clamp(a.z, -0.34, 0.34) };
  }
  if (boneId.endsWith('_pip')) {
    return { x: clamp(a.x, -2 * DEG, 114 * DEG), y: 0, z: 0 };
  }
  // DIP joints
  return { x: clamp(a.x, -2 * DEG, 78 * DEG), y: 0, z: 0 };
}

// ---------------------------------------------------------------------------
// Live Fingertip & Dorsal-MP Target Evaluators + Ch 2.5 DLS Contact IK Solver
// ---------------------------------------------------------------------------

export function computeFingertipFrame(
  pose: HandPoseMap,
  finger: FingerName,
): { pos: Vec3; pulpNormal: Vec3 } {
  const frames = computeWorldBoneFrames(pose);
  const spec = FINGER_SPECS.find((f) => f.name === finger)!;
  const distalDef = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[2]]];
  const dFrame = frames[distalDef.index];
  const tipLocal: Vec3 = {
    x: spec.tip.x - distalDef.head.x,
    y: spec.tip.y - distalDef.head.y,
    z: spec.tip.z - distalDef.head.z,
  };
  const rTip = quatRotateVec(dFrame.quat, tipLocal);
  const pulpLocal: Vec3 = {
    x: -spec.nailDir.x,
    y: -spec.nailDir.y,
    z: -spec.nailDir.z,
  };
  const rNorm = quatRotateVec(dFrame.quat, pulpLocal);
  return {
    pos: { x: dFrame.pos.x + rTip.x, y: dFrame.pos.y + rTip.y, z: dFrame.pos.z + rTip.z },
    pulpNormal: rNorm,
  };
}

/** Sample a point + outward dorsal surface normal on a curled finger's middle phalanx (MP). */
export function computeFingerMiddlePhalanxTarget(
  pose: HandPoseMap,
  finger: Exclude<FingerName, 'thumb'>,
  tAlong = 0.55,
  extraOffsetCm = 0.0,
): { pos: Vec3; dorsalNormal: Vec3 } {
  const frames = computeWorldBoneFrames(pose);
  const spec = FINGER_SPECS.find((f) => f.name === finger)!;
  const mpDef = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[1]]];
  const frame = frames[mpDef.index];
  const len = Math.hypot(
    mpDef.tail.x - mpDef.head.x,
    mpDef.tail.y - mpDef.head.y,
    mpDef.tail.z - mpDef.head.z,
  );
  const dirLocal: Vec3 = {
    x: (mpDef.tail.x - mpDef.head.x) / (len || 1),
    y: (mpDef.tail.y - mpDef.head.y) / (len || 1),
    z: (mpDef.tail.z - mpDef.head.z) / (len || 1),
  };
  const localPt: Vec3 = {
    x: dirLocal.x * len * tAlong,
    y: dirLocal.y * len * tAlong,
    z: dirLocal.z * len * tAlong,
  };
  const dNorm = quatRotateVec(frame.quat, spec.nailDir);
  const rPt = quatRotateVec(frame.quat, localPt);
  // Rest surface distance from centerline is ~0.80 * mid-phalanx dorsal thickness + thumb pulp radius
  const surfaceR = (spec.radii[1] + spec.radii[2]) * 0.5 + extraOffsetCm;
  return {
    pos: {
      x: frame.pos.x + rPt.x + dNorm.x * surfaceR,
      y: frame.pos.y + rPt.y + dNorm.y * surfaceR,
      z: frame.pos.z + rPt.z + dNorm.z * surfaceR,
    },
    dorsalNormal: dNorm,
  };
}

/**
 * Vol II Ch 2.5: 15-iteration Damped Least-Squares (Levenberg–Marquardt) Thumb Contact IK!
 * Solves 6 thumb DOFs (cmc.x/y/z, mcp.x/z, ip.x) to bring the thumb pulp center & normal
 * flush onto a live target (OK pad-to-pad OR Fist/Peace/Pointing dorsal MP crest),
 * enforcing Table 2.1 clamp boxes & curled IP1 ∈ [+12°, +55°] every single iteration!
 */
export function solveThumbContactIK(
  pose: HandPoseMap,
  targetWorldPos: Vec3,
  targetNormal: Vec3,
  weightNormal = 0.55,
  iterations = 15,
  dampingLambda = 0.08,
  ipMinDeg = 12,
  ipMaxDeg = 55,
): HandPoseMap {
  const out = {} as HandPoseMap;
  for (const b of BONE_DEFS) out[b.id] = { ...pose[b.id] };

  // Slightly offset thumb target backward along pulpNormal so bone tip targets match pad surface
  const thumbPadRadius = FINGER_SPECS[0].radii[3] * 0.72;
  const dofIds: Array<{ bone: BoneId; axis: 'x' | 'y' | 'z' }> = [
    { bone: 'thumb_cmc', axis: 'x' },
    { bone: 'thumb_cmc', axis: 'y' },
    { bone: 'thumb_cmc', axis: 'z' },
    { bone: 'thumb_mcp', axis: 'x' },
    { bone: 'thumb_mcp', axis: 'z' },
    { bone: 'thumb_ip', axis: 'x' },
  ];

  // Goal thumb pulp normal opposes targetNormal (pad-to-pad kissing or flush wrap!)
  const goalNx = -targetNormal.x;
  const goalNy = -targetNormal.y;
  const goalNz = -targetNormal.z;

  const eps = 1e-3;
  const nRows = 6;
  const nCols = 6;

  const evalRes = (p: HandPoseMap): number[] => {
    const f = computeFingertipFrame(p, 'thumb');
    const padX = f.pos.x + f.pulpNormal.x * thumbPadRadius;
    const padY = f.pos.y + f.pulpNormal.y * thumbPadRadius;
    const padZ = f.pos.z + f.pulpNormal.z * thumbPadRadius;
    return [
      targetWorldPos.x - padX,
      targetWorldPos.y - padY,
      targetWorldPos.z - padZ,
      (goalNx - f.pulpNormal.x) * weightNormal,
      (goalNy - f.pulpNormal.y) * weightNormal,
      (goalNz - f.pulpNormal.z) * weightNormal,
    ];
  };

  for (let it = 0; it < iterations; it++) {
    const r0 = evalRes(out);
    const err2 = r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2];
    const nErr2 = r0[3] * r0[3] + r0[4] * r0[4] + r0[5] * r0[5];
    if (err2 < 0.002 && nErr2 < 0.015) break;

    // Build 6x6 finite-difference Jacobian J
    const J: number[][] = Array.from({ length: nRows }, () => new Array(nCols).fill(0));
    for (let c = 0; c < nCols; c++) {
      const { bone, axis } = dofIds[c];
      const orig = out[bone][axis];
      out[bone][axis] = orig + eps;
      const r1 = evalRes(out);
      out[bone][axis] = orig;
      for (let row = 0; row < nRows; row++) {
        // r = target - f => df/dtheta = -(r1 - r0) / eps
        J[row][c] = -(r1[row] - r0[row]) / eps;
      }
    }

    // Solve (J^T J + lambda^2 I) dq = J^T r0 via simple 6x6 Gaussian elimination
    const lam2 = dampingLambda * dampingLambda;
    const A: number[][] = Array.from({ length: nCols }, () => new Array(nCols).fill(0));
    const rhs = new Array(nCols).fill(0);
    for (let i = 0; i < nCols; i++) {
      for (let j = 0; j < nCols; j++) {
        let sum = 0;
        for (let row = 0; row < nRows; row++) sum += J[row][i] * J[row][j];
        A[i][j] = sum + (i === j ? lam2 : 0);
      }
      let sR = 0;
      for (let row = 0; row < nRows; row++) sR += J[row][i] * r0[row];
      rhs[i] = sR;
    }

    // Gaussian elimination with partial pivoting
    for (let k = 0; k < nCols; k++) {
      let maxRow = k;
      let maxVal = Math.abs(A[k][k]);
      for (let i = k + 1; i < nCols; i++) {
        if (Math.abs(A[i][k]) > maxVal) {
          maxVal = Math.abs(A[i][k]);
          maxRow = i;
        }
      }
      if (maxVal < 1e-10) continue;
      if (maxRow !== k) {
        [A[k], A[maxRow]] = [A[maxRow], A[k]];
        [rhs[k], rhs[maxRow]] = [rhs[maxRow], rhs[k]];
      }
      for (let i = k + 1; i < nCols; i++) {
        const factor = A[i][k] / A[k][k];
        for (let j = k; j < nCols; j++) A[i][j] -= factor * A[k][j];
        rhs[i] -= factor * rhs[k];
      }
    }
    const dq = new Array(nCols).fill(0);
    for (let i = nCols - 1; i >= 0; i--) {
      let sum = rhs[i];
      for (let j = i + 1; j < nCols; j++) sum -= A[i][j] * dq[j];
      dq[i] = Math.abs(A[i][i]) > 1e-10 ? sum / A[i][i] : 0;
    }

    // Step with backtracking line search so clamping never blows up error!
    const curCost =
      r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2] +
      r0[3] * r0[3] + r0[4] * r0[4] + r0[5] * r0[5];
    const baseSnapshot = {
      cmc: { ...out.thumb_cmc },
      mcp: { ...out.thumb_mcp },
      ip: { ...out.thumb_ip },
    };
    let accepted = false;
    for (let ls = 0; ls < 5; ls++) {
      const alpha = Math.pow(0.5, ls);
      out.thumb_cmc = { ...baseSnapshot.cmc };
      out.thumb_mcp = { ...baseSnapshot.mcp };
      out.thumb_ip = { ...baseSnapshot.ip };
      for (let c = 0; c < nCols; c++) {
        const { bone, axis } = dofIds[c];
        out[bone][axis] += clamp(dq[c] * alpha, -0.22, 0.22);
      }
      out.thumb_cmc = clampJointROM('thumb_cmc', out.thumb_cmc);
      out.thumb_mcp = clampJointROM('thumb_mcp', out.thumb_mcp);
      out.thumb_ip = clampJointROM('thumb_ip', out.thumb_ip);
      out.thumb_ip.x = clamp(out.thumb_ip.x, ipMinDeg * DEG, ipMaxDeg * DEG);
      const rTry = evalRes(out);
      const tryCost =
        rTry[0] * rTry[0] + rTry[1] * rTry[1] + rTry[2] * rTry[2] +
        rTry[3] * rTry[3] + rTry[4] * rTry[4] + rTry[5] * rTry[5];
      if (tryCost < curCost - 1e-6) {
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      out.thumb_cmc = baseSnapshot.cmc;
      out.thumb_mcp = baseSnapshot.mcp;
      out.thumb_ip = baseSnapshot.ip;
      break;
    }
  }

  return out;
}

// ---------------------------------------------------------------------------
// Vol II Ch 2.4 & Ch 3.4 — Exact Base Pose Tables + Pre-Solved Contact IK
// ---------------------------------------------------------------------------

function buildBaseGestures(): GestureSpec[] {
  // Base Fist: CMC4/5 +12°/+20°, MCP [86,90,94,98]°, PIP [105,111,113,112]°, DIP [68,72,75,72]°
  const rawFist = makePose({
    wrist: { x: -4 * DEG, y: -6 * DEG, z: 2 * DEG },
    ring_cmc: { x: 12 * DEG, y: 0, z: 0 },
    pinky_cmc: { x: 20 * DEG, y: 0, z: 0 },
    thumb_cmc: { x: 22 * DEG, y: 12 * DEG, z: 9 * DEG },
    thumb_mcp: { x: 30 * DEG, y: 0, z: 0 },
    thumb_ip: { x: 30 * DEG, y: 0, z: 0 },
    index_mcp: { x: 86 * DEG, y: 0, z: 3 * DEG },
    index_pip: { x: 105 * DEG, y: 0, z: 0 },
    index_dip: { x: 68 * DEG, y: 0, z: 0 },
    middle_mcp: { x: 90 * DEG, y: 0, z: 0 * DEG },
    middle_pip: { x: 111 * DEG, y: 0, z: 0 },
    middle_dip: { x: 72 * DEG, y: 0, z: 0 },
    ring_mcp: { x: 94 * DEG, y: 0, z: -3 * DEG },
    ring_pip: { x: 113 * DEG, y: 0, z: 0 },
    ring_dip: { x: 75 * DEG, y: 0, z: 0 },
    pinky_mcp: { x: 98 * DEG, y: 0, z: -6 * DEG },
    pinky_pip: { x: 112 * DEG, y: 0, z: 0 },
    pinky_dip: { x: 72 * DEG, y: 0, z: 0 },
  });
  // Shift flexed thumb wrap slightly lower/distally & ulnarly onto flat dorsal MP2 & MP3 pads
  const mp2Target = computeFingerMiddlePhalanxTarget(rawFist, 'index', 0.68, 0.03);
  const mp3Target = computeFingerMiddlePhalanxTarget(rawFist, 'middle', 0.56, 0.03);
  const fistTarget = {
    x: mp2Target.pos.x * 0.36 + mp3Target.pos.x * 0.64,
    y: (mp2Target.pos.y * 0.36 + mp3Target.pos.y * 0.64) - 0.16,
    z: mp2Target.pos.z * 0.36 + mp3Target.pos.z * 0.64,
  };
  const fistNormal = {
    x: mp2Target.dorsalNormal.x * 0.36 + mp3Target.dorsalNormal.x * 0.64,
    y: mp2Target.dorsalNormal.y * 0.36 + mp3Target.dorsalNormal.y * 0.64,
    z: mp2Target.dorsalNormal.z * 0.36 + mp3Target.dorsalNormal.z * 0.64,
  };
  const fistSolved = solveThumbContactIK(rawFist, fistTarget, fistNormal, 0.04, 34, 0.05, 16, 48);

  // Base OK / Pinch: teardrop "O", exact pad-to-pad contact (dist < 0.5 mm)!
  const rawPinch = makePose({
    wrist: { x: -2 * DEG, y: -14 * DEG, z: 2 * DEG },
    ring_cmc: { x: 6 * DEG, y: 0, z: 0 },
    pinky_cmc: { x: 10 * DEG, y: 0, z: 0 },
    thumb_cmc: { x: 15 * DEG, y: 35 * DEG, z: 5 * DEG },
    thumb_mcp: { x: 18 * DEG, y: 0, z: 0 },
    thumb_ip: { x: 22 * DEG, y: 0, z: 0 },
    index_mcp: { x: 50 * DEG, y: 0, z: 0 },
    index_pip: { x: 62 * DEG, y: 0, z: 0 },
    index_dip: { x: 36 * DEG, y: 0, z: 0 },
    middle_mcp: { x: 16 * DEG, y: 0, z: -2 * DEG },
    middle_pip: { x: 18 * DEG, y: 0, z: 0 },
    middle_dip: { x: 12 * DEG, y: 0, z: 0 },
    ring_mcp: { x: 26 * DEG, y: 0, z: -6 * DEG },
    ring_pip: { x: 28 * DEG, y: 0, z: 0 },
    ring_dip: { x: 18 * DEG, y: 0, z: 0 },
    pinky_mcp: { x: 36 * DEG, y: 0, z: -10 * DEG },
    pinky_pip: { x: 38 * DEG, y: 0, z: 0 },
    pinky_dip: { x: 24 * DEG, y: 0, z: 0 },
  });
  const idxFrame = computeFingertipFrame(rawPinch, 'index');
  const idxPadR = FINGER_SPECS[1].radii[3] * 0.72;
  const idxPadPos: Vec3 = {
    x: idxFrame.pos.x + idxFrame.pulpNormal.x * idxPadR,
    y: idxFrame.pos.y + idxFrame.pulpNormal.y * idxPadR,
    z: idxFrame.pos.z + idxFrame.pulpNormal.z * idxPadR,
  };
  const pinchSolved = solveThumbContactIK(
    rawPinch,
    idxPadPos,
    idxFrame.pulpNormal,
    0.0,
    40,
    0.04,
    14,
    48,
  );

  // Base Peace: II/III straight & splayed ~22°, IV/V curled tight, thumb flush over dorsal MP4!
  const rawPeace = makePose({
    wrist: { x: -1 * DEG, y: -4 * DEG, z: -2 * DEG },
    ring_cmc: { x: 14 * DEG, y: 0, z: 0 },
    pinky_cmc: { x: 26 * DEG, y: 0, z: 0 },
    thumb_cmc: { x: 22 * DEG, y: 8 * DEG, z: 18 * DEG },
    thumb_mcp: { x: 32 * DEG, y: 0, z: 0 },
    thumb_ip: { x: 32 * DEG, y: 0, z: 0 },
    index_mcp: { x: 0, y: 0, z: -12 * DEG },
    index_pip: { x: 0, y: 0, z: 0 },
    index_dip: { x: 0, y: 0, z: 0 },
    middle_mcp: { x: 0, y: 0, z: 10 * DEG },
    middle_pip: { x: 0, y: 0, z: 0 },
    middle_dip: { x: 0, y: 0, z: 0 },
    ring_mcp: { x: 92 * DEG, y: 0, z: -2 * DEG },
    ring_pip: { x: 106 * DEG, y: 0, z: 0 },
    ring_dip: { x: 70 * DEG, y: 0, z: 0 },
    pinky_mcp: { x: 98 * DEG, y: 0, z: -6 * DEG },
    pinky_pip: { x: 106 * DEG, y: 0, z: 0 },
    pinky_dip: { x: 68 * DEG, y: 0, z: 0 },
  });
  const mp4Target = computeFingerMiddlePhalanxTarget(rawPeace, 'ring', 0.50, 0.04);
  const peaceSolved = solveThumbContactIK(rawPeace, mp4Target.pos, mp4Target.dorsalNormal, 0.04, 36, 0.05, 16, 48);

  // Base Point: II straight, III/IV/V curled tight, thumb flush over dorsal MP3!
  const rawPoint = makePose({
    wrist: { x: -3 * DEG, y: -11 * DEG, z: 1 * DEG },
    ring_cmc: { x: 12 * DEG, y: 0, z: 0 },
    pinky_cmc: { x: 24 * DEG, y: 0, z: 0 },
    thumb_cmc: { x: 22 * DEG, y: 10 * DEG, z: 12 * DEG },
    thumb_mcp: { x: 28 * DEG, y: 0, z: 0 },
    thumb_ip: { x: 28 * DEG, y: 0, z: 0 },
    index_mcp: { x: -2 * DEG, y: 0, z: -1 * DEG },
    index_pip: { x: 2 * DEG, y: 0, z: 0 },
    index_dip: { x: 1 * DEG, y: 0, z: 0 },
    middle_mcp: { x: 90 * DEG, y: 0, z: 0 },
    middle_pip: { x: 105 * DEG, y: 0, z: 0 },
    middle_dip: { x: 70 * DEG, y: 0, z: 0 },
    ring_mcp: { x: 94 * DEG, y: 0, z: -3 * DEG },
    ring_pip: { x: 108 * DEG, y: 0, z: 0 },
    ring_dip: { x: 72 * DEG, y: 0, z: 0 },
    pinky_mcp: { x: 98 * DEG, y: 0, z: -6 * DEG },
    pinky_pip: { x: 106 * DEG, y: 0, z: 0 },
    pinky_dip: { x: 68 * DEG, y: 0, z: 0 },
  });
  const mp3PointTarget = computeFingerMiddlePhalanxTarget(rawPoint, 'middle', 0.50, 0.04);
  const pointSolved = solveThumbContactIK(rawPoint, mp3PointTarget.pos, mp3PointTarget.dorsalNormal, 0.04, 36, 0.05, 16, 48);

  return [
    {
      id: 'idle',
      label: 'Alive',
      pose: makePose({
        wrist: { x: -3 * DEG, y: -8 * DEG, z: 1 * DEG },
        palm: { x: 1 * DEG, y: 0, z: 0 },
        ring_cmc: { x: 3 * DEG, y: 0, z: 0 },
        pinky_cmc: { x: 6 * DEG, y: 0, z: 0 },
        thumb_cmc: { x: 8 * DEG, y: 6 * DEG, z: 2 * DEG },
        thumb_mcp: { x: 8 * DEG, y: 0, z: 0 },
        thumb_ip: { x: 6 * DEG, y: 0, z: 0 },
        index_mcp: { x: 11 * DEG, y: 0, z: -2 * DEG },
        index_pip: { x: 15 * DEG, y: 0, z: 0 },
        index_dip: { x: 10 * DEG, y: 0, z: 0 },
        middle_mcp: { x: 16 * DEG, y: 0, z: 0 },
        middle_pip: { x: 20 * DEG, y: 0, z: 0 },
        middle_dip: { x: 13 * DEG, y: 0, z: 0 },
        ring_mcp: { x: 21 * DEG, y: 0, z: 1 * DEG },
        ring_pip: { x: 24 * DEG, y: 0, z: 0 },
        ring_dip: { x: 16 * DEG, y: 0, z: 0 },
        pinky_mcp: { x: 25 * DEG, y: 0, z: 2 * DEG },
        pinky_pip: { x: 27 * DEG, y: 0, z: 0 },
        pinky_dip: { x: 17 * DEG, y: 0, z: 0 },
      }),
    },
    {
      id: 'open',
      label: 'Open',
      pose: makePose({
        wrist: { x: -3 * DEG, y: 0, z: 0 },
        ring_cmc: { x: 0, y: 0, z: 0 },
        pinky_cmc: { x: 0, y: 0, z: 0 },
        // Vol II Ch 2.4 Open: gentle radial abduction, ZERO reverse IP1 hook!
        thumb_cmc: { x: -4 * DEG, y: 0, z: -8 * DEG },
        thumb_mcp: { x: 4 * DEG, y: 0, z: 0 },
        thumb_ip: { x: 2 * DEG, y: 0, z: 0 },
        index_mcp: { x: -3 * DEG, y: 0, z: -8 * DEG },
        index_pip: { x: 1 * DEG, y: 0, z: 0 },
        index_dip: { x: 1 * DEG, y: 0, z: 0 },
        middle_mcp: { x: -3 * DEG, y: 0, z: 0 },
        middle_pip: { x: 1 * DEG, y: 0, z: 0 },
        middle_dip: { x: 1 * DEG, y: 0, z: 0 },
        ring_mcp: { x: -2 * DEG, y: 0, z: 6 * DEG },
        ring_pip: { x: 2 * DEG, y: 0, z: 0 },
        ring_dip: { x: 1 * DEG, y: 0, z: 0 },
        pinky_mcp: { x: -1 * DEG, y: 0, z: 12 * DEG },
        pinky_pip: { x: 2 * DEG, y: 0, z: 0 },
        pinky_dip: { x: 2 * DEG, y: 0, z: 0 },
      }),
    },
    {
      id: 'wave',
      label: 'Wave',
      pose: makePose({
        wrist: { x: -2 * DEG, y: 2 * DEG, z: 3 * DEG },
        ring_cmc: { x: 1 * DEG, y: 0, z: 0 },
        pinky_cmc: { x: 2 * DEG, y: 0, z: 0 },
        thumb_cmc: { x: 2 * DEG, y: 0, z: -2 * DEG },
        thumb_mcp: { x: 5 * DEG, y: 0, z: 0 },
        thumb_ip: { x: 4 * DEG, y: 0, z: 0 },
        index_mcp: { x: 3 * DEG, y: 0, z: -4 * DEG },
        index_pip: { x: 5 * DEG, y: 0, z: 0 },
        index_dip: { x: 3 * DEG, y: 0, z: 0 },
        middle_mcp: { x: 4 * DEG, y: 0, z: 0 },
        middle_pip: { x: 6 * DEG, y: 0, z: 0 },
        middle_dip: { x: 4 * DEG, y: 0, z: 0 },
        ring_mcp: { x: 5 * DEG, y: 0, z: 3 * DEG },
        ring_pip: { x: 6 * DEG, y: 0, z: 0 },
        ring_dip: { x: 4 * DEG, y: 0, z: 0 },
        pinky_mcp: { x: 6 * DEG, y: 0, z: 6 * DEG },
        pinky_pip: { x: 7 * DEG, y: 0, z: 0 },
        pinky_dip: { x: 4 * DEG, y: 0, z: 0 },
      }),
    },
    { id: 'fist', label: 'Fist', pose: fistSolved },
    { id: 'pinch', label: 'OK / Pinch', pose: pinchSolved },
    { id: 'peace', label: 'Peace', pose: peaceSolved },
    {
      id: 'claw',
      label: 'Claw',
      pose: makePose({
        wrist: { x: -4 * DEG, y: -5 * DEG, z: 0 },
        ring_cmc: { x: 6 * DEG, y: 0, z: 0 },
        pinky_cmc: { x: 12 * DEG, y: 0, z: 0 },
        thumb_cmc: { x: 14 * DEG, y: 10 * DEG, z: 2 * DEG },
        thumb_mcp: { x: 22 * DEG, y: 0, z: 0 },
        thumb_ip: { x: 42 * DEG, y: 0, z: 0 },
        index_mcp: { x: 22 * DEG, y: 0, z: -3 * DEG },
        index_pip: { x: 78 * DEG, y: 0, z: 0 },
        index_dip: { x: 52 * DEG, y: 0, z: 0 },
        middle_mcp: { x: 25 * DEG, y: 0, z: 0 },
        middle_pip: { x: 84 * DEG, y: 0, z: 0 },
        middle_dip: { x: 56 * DEG, y: 0, z: 0 },
        ring_mcp: { x: 28 * DEG, y: 0, z: 2 * DEG },
        ring_pip: { x: 88 * DEG, y: 0, z: 0 },
        ring_dip: { x: 58 * DEG, y: 0, z: 0 },
        pinky_mcp: { x: 32 * DEG, y: 0, z: 4 * DEG },
        pinky_pip: { x: 86 * DEG, y: 0, z: 0 },
        pinky_dip: { x: 56 * DEG, y: 0, z: 0 },
      }),
    },
    { id: 'point', label: 'Point', pose: pointSolved },
  ];
}

export const GESTURE_SPECS: readonly GestureSpec[] = buildBaseGestures();

export const GESTURE_BY_ID: Record<GestureId, GestureSpec> = GESTURE_SPECS.reduce(
  (acc, g) => {
    acc[g.id] = g;
    return acc;
  },
  {} as Record<GestureId, GestureSpec>,
);

/**
 * Realistic double-peak arterial cardiac pulse ("lub-dub") waveform [0, 1].
 */
export function sampleCardiacPulse(timeSec: number, bpm = 68): number {
  const safeBpm = Math.max(30, Math.min(180, bpm));
  const period = 60 / safeBpm;
  const phase = (((timeSec % period) + period) % period) / period;
  const lub = Math.exp(-Math.pow((phase - 0.16) / 0.055, 2));
  const dub = 0.48 * Math.exp(-Math.pow((phase - 0.34) / 0.068, 2));
  return Math.max(0, Math.min(1, lub + dub));
}

/** Smooth respiratory cycle returning [-1, 1] (~13 breaths/minute). */
export function sampleBreath(timeSec: number): number {
  const cycle = timeSec * 0.22 * Math.PI * 2;
  return Math.sin(cycle) * 0.78 + Math.sin(cycle * 2 - 0.8) * 0.22;
}

/** Frame-rate independent exponential damping. */
export function damp(current: number, target: number, lambda: number, dt: number): number {
  return current + (target - current) * (1 - Math.exp(-lambda * Math.max(0, dt)));
}

/**
 * Compute dynamic living target pose for a given gesture, clock time,
 * pointer gaze offset, cardiac pulse, and optional manual finger overrides.
 */
export function evaluateTargetPose(
  gestureId: GestureId,
  timeSec: number,
  pulse: number,
  gazeX: number,
  gazeY: number,
  overrides: FingerOverrides,
): HandPoseMap {
  const base = GESTURE_BY_ID[gestureId].pose;
  const breath = sampleBreath(timeSec);

  const out = {} as HandPoseMap;
  for (const b of BONE_DEFS) {
    out[b.id] = { ...base[b.id] };
  }

  out.forearm = { x: 0, y: 0, z: 0 };

  out.wrist.x += breath * 0.032 + gazeY * 0.14 + pulse * 0.005;
  out.wrist.y += Math.sin(timeSec * 0.42) * 0.042 + gazeX * 0.18;
  out.wrist.z += Math.cos(timeSec * 0.31) * 0.024 - gazeX * 0.09;

  out.palm.x += breath * 0.010 + pulse * 0.003;

  const isLockedContact =
    gestureId === 'pinch' || gestureId === 'fist' || gestureId === 'peace' || gestureId === 'point';
  const microScale = isLockedContact ? 0.28 : 1.0;

  const fingers: FingerName[] = ['thumb', 'index', 'middle', 'ring', 'pinky'];
  fingers.forEach((f, idx) => {
    const ph = idx * 1.17;
    const micro =
      (Math.sin(timeSec * (1.1 + idx * 0.14) + ph) * 0.015 +
        Math.sin(timeSec * (2.3 + idx * 0.23) + ph * 1.7) * 0.006 +
        breath * (0.016 + idx * 0.003)) *
      microScale;

    if (f === 'thumb') {
      out.thumb_cmc.z += micro * 0.4;
      out.thumb_mcp.x += micro * 0.6;
      out.thumb_ip.x += micro * 0.7;
    } else {
      out[`${f}_mcp` as BoneId].x += micro * 0.55;
      out[`${f}_pip` as BoneId].x += micro * 0.85;
      out[`${f}_dip` as BoneId].x += micro * 0.60;
    }
  });

  if (gestureId === 'wave') {
    const w = Math.sin(timeSec * 3.1);
    out.wrist.z += w * 0.24;
    out.wrist.y += Math.sin(timeSec * 1.55) * 0.08;
    fingers.forEach((f, i) => {
      if (f === 'thumb') return;
      const lag = Math.sin(timeSec * 3.1 - i * 0.38) * 0.08;
      out[`${f}_mcp` as BoneId].z += lag * 0.45;
      out[`${f}_pip` as BoneId].x += Math.max(0, lag) * 0.58;
    });
  } else if (gestureId === 'point') {
    out.index_mcp.z -= gazeX * 0.08;
    out.index_mcp.x += gazeY * 0.06;
  }

  // Optional user manual curl overrides with JT sympathetic ring drag & zero-hyperextension thumb!
  if (overrides.enabled) {
    const ringDrag = applyJuncturaeTendinumCoupling(overrides.ring - 0.3);
    const applyCurl = (f: FingerName, curl: number) => {
      const c = clamp(curl, 0, 1);
      if (f === 'thumb') {
        const autoPronRad = ((computeThumbAutoPronationDeg(c) - THUMB_PRONATION_REST_DEG) * Math.PI) / 180;
        out.thumb_cmc = {
          x: -0.05 + c * 0.52,
          y: 0.0 + autoPronRad * 0.72,
          z: 0.04 + c * 0.68,
        };
        out.thumb_mcp = { x: 0.04 + c * 0.68, y: 0, z: 0 };
        out.thumb_ip = { x: 0.03 + c * 0.78, y: 0, z: 0 };
      } else {
        const splayKeep = out[`${f}_mcp` as BoneId].z * (1 - c * 0.92);
        const mcp = -0.04 + c * (96 * DEG);
        const pip = 0.02 + c * (106 * DEG);
        const dip = pip * 0.66; // ORL coupling!
        out[`${f}_mcp` as BoneId] = { x: mcp, y: 0, z: splayKeep };
        out[`${f}_pip` as BoneId] = { x: pip, y: 0, z: 0 };
        out[`${f}_dip` as BoneId] = { x: dip, y: 0, z: 0 };
      }
    };
    applyCurl('thumb', overrides.thumb);
    applyCurl('index', clamp(overrides.index + ringDrag.indexDrag * 0.18, 0, 1));
    applyCurl('middle', clamp(overrides.middle + ringDrag.middleDrag * 0.45, 0, 1));
    applyCurl('ring', overrides.ring);
    applyCurl('pinky', clamp(overrides.pinky + ringDrag.pinkyDrag * 0.50, 0, 1));
    out.ring_cmc = { x: overrides.ring * (12 * DEG), y: 0, z: 0 };
    out.pinky_cmc = { x: overrides.pinky * (24 * DEG), y: 0, z: 0 };
  }

  for (const b of BONE_DEFS) {
    out[b.id] = clampJointROM(b.id, out[b.id]);
  }
  return out;
}

export function computeFingertipPositions(pose: HandPoseMap): Record<FingerName, Vec3> {
  const frames = computeWorldBoneFrames(pose);
  const tips = {} as Record<FingerName, Vec3>;
  for (const spec of FINGER_SPECS) {
    const distalDef = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[2]]];
    const dFrame = frames[distalDef.index];
    const tipLocal: Vec3 = {
      x: spec.tip.x - distalDef.head.x,
      y: spec.tip.y - distalDef.head.y,
      z: spec.tip.z - distalDef.head.z,
    };
    const rTip = quatRotateVec(dFrame.quat, tipLocal);
    tips[spec.name] = {
      x: dFrame.pos.x + rTip.x,
      y: dFrame.pos.y + rTip.y,
      z: dFrame.pos.z + rTip.z,
    };
  }
  return tips;
}
