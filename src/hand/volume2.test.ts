import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BONE_DEFS,
  BONE_INDEX_BY_ID,
  FINGER_SPECS,
  LANDMARKS,
  buildHandMeshData,
  computeSkinWeights,
  handSDF,
} from './anatomy';
import {
  computeSignedMeshVolume,
  smootherstep,
  smootherstepD1,
  smootherstepD2,
  smax2,
  smin2,
  taubinFairMesh,
} from './geometryMath';
import {
  VEIN_HEIGHT_TO_SIGMA_MAX,
  VEIN_HEIGHT_TO_SIGMA_MIN,
  VEIN_SIGMA_MULTIPLIER,
  sampleDorsalVeinDAG,
} from './vascular';
import {
  GESTURE_BY_ID,
  clampJointROM,
  computeFingerMiddlePhalanxTarget,
  computeFingertipFrame,
  validateThumbFlexionSigns,
} from './kinematics';
import {
  computeHertzPatchRadius,
  computeSphericalCapVolume,
  createHandDeformer,
  evaluateHandDeformation,
  resolveContactSphereVertex,
} from './deformation';

const DEG = Math.PI / 180;

function measureDepthCm(x: number, y: number): { zMin: number; zMax: number; depth: number } {
  let zMin = 0;
  let zMax = 0;
  let inside = false;
  for (let z = -3.5; z <= 4.5; z += 0.04) {
    if (handSDF(x, y, z) <= 0) {
      if (!inside) {
        zMin = z;
        inside = true;
      }
      zMax = z;
    }
  }
  return { zMin, zMax, depth: inside ? zMax - zMin : 0 };
}

test('Vol II Ch 1.1: quintic smootherstep C² has zero 1st & 2nd derivatives at endpoints and cubic smin2/smax2 are smooth', () => {
  assert.equal(smootherstep(0, 1, 0), 0);
  assert.equal(smootherstep(0, 1, 1), 1);
  assert.equal(smootherstep(0, 1, 0.5), 0.5);
  assert.equal(smootherstepD1(0), 0);
  assert.equal(smootherstepD1(1), 0);
  assert.equal(smootherstepD2(0), 0);
  assert.equal(smootherstepD2(1), 0);
  assert.ok(smootherstepD1(0.5) > 1.8);

  const m = smin2(1.0, 1.0, 0.5);
  assert.ok(m < 1.0 && Math.abs(m - (1.0 - 0.5 / 6.0)) < 1e-6);
  assert.ok(Math.abs(smax2(1.0, 1.0, 0.5) - (1.0 + 0.5 / 6.0)) < 1e-6);
});

test('Vol II Ch 1.1, 1.2, 1.6, 1.7: Taubin preserves volume, 2:1 wedge depth, no snuffbox crater, wide Boussinesq veins', () => {
  // Check 2:1 teardrop side-profile wedge (wrist ~34-38 mm, thenar >= 45 mm, MC3 ~29-34 mm)
  const wrist = measureDepthCm(0.0, -2.5);
  const thenar = measureDepthCm(2.15, 3.45);
  const mc3 = measureDepthCm(0.0, 7.6);
  assert.ok(wrist.depth >= 3.2 && wrist.depth <= 3.9, `Expected wrist depth 3.2-3.9 cm, got ${wrist.depth.toFixed(2)}`);
  assert.ok(thenar.depth >= 4.4 && thenar.depth <= 6.2, `Expected thenar peak depth 4.4-6.2 cm, got ${thenar.depth.toFixed(2)}`);
  assert.ok(mc3.depth >= 2.7 && mc3.depth <= 3.6, `Expected MC3 depth 2.7-3.6 cm, got ${mc3.depth.toFixed(2)}`);
  assert.ok(thenar.depth > mc3.depth * 1.28, `Expected teardrop wedge thenar > 1.28x MC3, got ${thenar.depth.toFixed(2)} vs ${mc3.depth.toFixed(2)}`);

  // Check Boussinesq dorsal vein spreading ratio & height/sigma ratio
  assert.equal(VEIN_SIGMA_MULTIPLIER, 2.1);
  assert.ok(VEIN_HEIGHT_TO_SIGMA_MIN >= 0.17 && VEIN_HEIGHT_TO_SIGMA_MAX <= 0.29);
  const vSample = sampleDorsalVeinDAG(1.24, 3.18);
  assert.ok(vSample.heightCm > 0.03 && vSample.heightCm < 0.14, `Expected gentle vein relief height, got ${vSample.heightCm}`);
  assert.ok(vSample.opticalWeight > 0.18);

  // Check Taubin λ|μ volume preservation (<2% volume drift!)
  const mesh = buildHandMeshData(0.38);
  const posCopy = new Float32Array(mesh.positions);
  const volBefore = computeSignedMeshVolume(posCopy, mesh.indices);
  taubinFairMesh(posCopy, mesh.indices, 3, 0.50, -0.53);
  const volAfter = computeSignedMeshVolume(posCopy, mesh.indices);
  const relDrift = Math.abs(volAfter - volBefore) / Math.max(1e-6, volBefore);
  assert.ok(relDrift < 0.02, `Taubin fairing drifted volume by ${(relDrift * 100).toFixed(2)}%`);
});

test('Vol II Ch 2.1–2.5: thumb sign-guard passes, IP1 never bends backward, OK pad-to-pad kisses, and wraps reach MP crests', () => {
  // 2.1 Startup dot-product sign-guard
  const checks = validateThumbFlexionSigns();
  for (const c of checks) {
    assert.ok(c.passed, `Thumb sign guard FAILED on ${c.boneId} (dot=${c.dotVal.toFixed(3)})`);
  }

  // 2.2 Hard Table 2.1 clamp boxes
  const ipBad = clampJointROM('thumb_ip', { x: -0.9, y: 0.4, z: 0.3 });
  assert.ok(ipBad.x >= -5 * DEG - 1e-6 && ipBad.x <= 80 * DEG + 1e-6);
  assert.equal(ipBad.y, 0);
  assert.equal(ipBad.z, 0);

  // 2.4 IP1 >= 0 across ALL core poses, and [12°, 55°] in posed curls
  assert.ok(GESTURE_BY_ID.open.pose.thumb_ip.x >= 0, 'Open thumb IP1 must not hyperextend backwards');
  for (const gId of ['fist', 'pinch', 'peace', 'point', 'claw'] as const) {
    const ipDeg = GESTURE_BY_ID[gId].pose.thumb_ip.x / DEG;
    assert.ok(ipDeg >= 12 && ipDeg <= 55, `${gId} thumb IP1=${ipDeg.toFixed(1)}° outside [12°, 55°]`);
  }

  // 2.5 OK / Pinch pad-to-pad contact accuracy & opposing normals
  const pinch = GESTURE_BY_ID.pinch.pose;
  const tf = computeFingertipFrame(pinch, 'thumb');
  const inf = computeFingertipFrame(pinch, 'index');
  const tR = FINGER_SPECS[0].radii[3] * 0.72;
  const iR = FINGER_SPECS[1].radii[3] * 0.72;
  const tPad = { x: tf.pos.x + tf.pulpNormal.x * tR, y: tf.pos.y + tf.pulpNormal.y * tR, z: tf.pos.z + tf.pulpNormal.z * tR };
  const iPad = { x: inf.pos.x + inf.pulpNormal.x * iR, y: inf.pos.y + inf.pulpNormal.y * iR, z: inf.pos.z + inf.pulpNormal.z * iR };
  const distOk = Math.hypot(tPad.x - iPad.x, tPad.y - iPad.y, tPad.z - iPad.z);
  const dotOk = tf.pulpNormal.x * inf.pulpNormal.x + tf.pulpNormal.y * inf.pulpNormal.y + tf.pulpNormal.z * inf.pulpNormal.z;
  assert.ok(distOk < 0.15, `OK pad-to-pad distance too wide: ${distOk.toFixed(3)} cm`);
  assert.ok(dotOk < 0.10, `OK pad normals should not point same way: dot=${dotOk.toFixed(3)}`);

  // Peace thumb touches close to dorsal MP4 crest
  const peace = GESTURE_BY_ID.peace.pose;
  const tfPeace = computeFingertipFrame(peace, 'thumb');
  const mp4 = computeFingerMiddlePhalanxTarget(peace, 'ring', 0.50, 0.04);
  const dPeace = Math.hypot(
    (tfPeace.pos.x + tfPeace.pulpNormal.x * tR) - mp4.pos.x,
    (tfPeace.pos.y + tfPeace.pulpNormal.y * tR) - mp4.pos.y,
    (tfPeace.pos.z + tfPeace.pulpNormal.z * tR) - mp4.pos.z,
  );
  assert.ok(dPeace < 1.8, `Peace thumb wrap should approach MP4 dorsal crest, dist=${dPeace.toFixed(2)} cm`);
});

test('Vol II Ch 3.1 & 3.4: rigid diaphyseal weight lock === 1.0 and Fist PIP > 100° with CMC4/5 cupping', () => {
  // Mid-shaft of middle proximal phalanx (s = 0.5) must lock 100% to middle_mcp!
  const bMid = BONE_DEFS[BONE_INDEX_BY_ID.middle_mcp];
  const mx = (bMid.head.x + bMid.tail.x) * 0.5;
  const my = (bMid.head.y + bMid.tail.y) * 0.5;
  const mz = (bMid.head.z + bMid.tail.z) * 0.5 - 0.55;
  const sw = computeSkinWeights(mx, my, mz);
  assert.equal(sw.indices[0], bMid.index);
  assert.equal(sw.weights[0], 1.0, `Expected rigid shaft lock 1.000, got ${sw.weights[0]}`);

  const fist = GESTURE_BY_ID.fist.pose;
  assert.ok(fist.index_pip.x / DEG >= 104);
  assert.ok(fist.middle_pip.x / DEG >= 110);
  assert.ok(fist.ring_pip.x / DEG >= 112);
  assert.ok(fist.pinky_pip.x / DEG >= 110);
  assert.ok(Math.abs(fist.ring_cmc.x / DEG - 12) < 1);
  assert.ok(fist.pinky_cmc.x / DEG >= 18 && fist.pinky_cmc.x / DEG <= 22, `Expected CMC5 in [18,22], got ${fist.pinky_cmc.x / DEG}`);
  assert.ok(LANDMARKS.middle_mcp.y > LANDMARKS.pinky_mcp.y);

  // Rigid diaphyseal lock strictly covers s in [0.22, 0.78]
  for (const s of [0.22, 0.5, 0.78]) {
    const sx = bMid.head.x + (bMid.tail.x - bMid.head.x) * s;
    const sy = bMid.head.y + (bMid.tail.y - bMid.head.y) * s;
    const sz = bMid.head.z + (bMid.tail.z - bMid.head.z) * s - 0.52;
    const swS = computeSkinWeights(sx, sy, sz);
    assert.equal(swS.indices[0], bMid.index, `s=${s} should lock to middle_mcp`);
    assert.equal(swS.weights[0], 1.0, `s=${s} expected 1.0, got ${swS.weights[0]}`);
  }

  // Pinky MCP5 ulnar/hypothenar feathering keeps weight smooth below MCP5 (no abrupt shelf)
  const bPinky = BONE_DEFS[BONE_INDEX_BY_ID.pinky_mcp];
  const swUlnarBelow = computeSkinWeights(bPinky.head.x - 0.55, bPinky.head.y - 0.45, bPinky.head.z + 0.15);
  assert.ok(swUlnarBelow.weights[0] < 0.92, `Expected feathered ulnar MCP5 weight below joint, got ${swUlnarBelow.weights[0]}`);
});

test('Vol II Ch 4: Hertzian patch, V_cap bulge, nail rigidity guard, and full 7-step deformation pipeline', () => {
  const a = computeHertzPatchRadius(0.7, 0.15);
  assert.ok(a > 0.3);
  const vCap = computeSphericalCapVolume(0.7, 0.15);
  assert.ok(vCap > 0);

  // Rigid nail vertex (nailRigidMask = 1.0) must NEVER move under contact
  const dispNail: [number, number, number] = [0, 0, 0];
  const resNail = resolveContactSphereVertex(0, 0, 0.5, 0, 0, 1, 0, 0, 0, 0.7, 0.6, 0.5, 0.26, 1.0, dispNail);
  assert.equal(dispNail[0], 0);
  assert.equal(dispNail[1], 0);
  assert.equal(dispNail[2], 0);
  assert.equal(resNail.penetration, 0);

  // Soft pulp vertex splits cleanly by kRatioSelf=0.50 & smooth tanh septum-clamps
  const dispSoft: [number, number, number] = [0, 0, 0];
  const resSoft = resolveContactSphereVertex(0, 0, 0.5, 0, 0, 1, 0, 0, 0, 0.7, 0.6, 0.5, 0.26, 0.0, dispSoft);
  assert.ok(resSoft.penetration > 0.08 && resSoft.penetration <= 0.26);
  assert.ok(dispSoft[2] > 0);

  // Full 7-step unified deformation on Fist pose
  const mesh = buildHandMeshData(0.38);
  assert.equal(mesh.webMask.length, mesh.vertexCount);
  let webVerts = 0;
  for (let i = 0; i < mesh.vertexCount; i++) {
    if (mesh.webMask[i] > 0.4) webVerts++;
    assert.ok(mesh.dqsWeight[i] >= 0.60, `dqsWeight dropped too sharply: ${mesh.dqsWeight[i]}`);
  }
  assert.ok(webVerts > 10, `Expected non-zero webMask vertices, got ${webVerts}`);

  // Zero zero-area degenerate triangles after fairing
  let degenerateTris = 0;
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const i0 = mesh.indices[t] * 3;
    const i1 = mesh.indices[t + 1] * 3;
    const i2 = mesh.indices[t + 2] * 3;
    const e1x = mesh.positions[i1] - mesh.positions[i0];
    const e1y = mesh.positions[i1 + 1] - mesh.positions[i0 + 1];
    const e1z = mesh.positions[i1 + 2] - mesh.positions[i0 + 2];
    const e2x = mesh.positions[i2] - mesh.positions[i0];
    const e2y = mesh.positions[i2 + 1] - mesh.positions[i0 + 1];
    const e2z = mesh.positions[i2 + 2] - mesh.positions[i0 + 2];
    const area2 = Math.hypot(e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x);
    if (area2 < 1e-8) degenerateTris++;
  }
  assert.equal(degenerateTris, 0, `Found ${degenerateTris} degenerate zero-area triangles`);

  const deformer = createHandDeformer(mesh);
  const buffers = {
    positions: new Float32Array(mesh.positions),
    normals: new Float32Array(mesh.normals),
    contactAttr: new Float32Array(mesh.vertexCount * 2),
  };
  const stats = evaluateHandDeformation(mesh, deformer, GESTURE_BY_ID.fist.pose, buffers, 0.0);
  assert.ok(stats.activeContactVerts > 0, `Expected active contact vertices in Fist, got ${stats.activeContactVerts}`);
  assert.ok(stats.maxPenetrationCm <= 0.36);

  for (let i = 0; i < buffers.positions.length; i++) {
    assert.ok(Number.isFinite(buffers.positions[i]));
    assert.ok(Number.isFinite(buffers.normals[i]));
  }
  for (let i = 0; i < buffers.contactAttr.length; i++) {
    assert.ok(buffers.contactAttr[i] >= 0 && buffers.contactAttr[i] <= 1.0001);
  }
});
