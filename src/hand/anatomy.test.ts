import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BONE_COUNT,
  BONE_DEFS,
  FINGER_SPECS,
  LANDMARKS,
  handSDF,
  handSDFNormal,
  computeSkinWeights,
  computeVascularAttributes,
  buildHandMeshData,
} from './anatomy';
import { DIGIT_MORPHOMETRY, MM_TO_SCENE } from './osteology';

test('skeleton defines 20 hierarchical bones including dynamic CMC4/CMC5 cupping hinges', () => {
  assert.equal(BONE_DEFS.length, BONE_COUNT);
  assert.equal(BONE_COUNT, 20);
  assert.equal(BONE_DEFS[0].id, 'forearm');
  assert.equal(BONE_DEFS[0].parentIndex, -1);
  assert.ok(BONE_DEFS.some((b) => b.id === 'ring_cmc'));
  assert.ok(BONE_DEFS.some((b) => b.id === 'pinky_cmc'));
  for (let i = 1; i < BONE_DEFS.length; i++) {
    assert.ok(BONE_DEFS[i].parentIndex >= 0 && BONE_DEFS[i].parentIndex < i);
  }
});

test('landmarks follow Buryanov & Kotiuk Table 1.1 ratios and steep diagonal knuckle arc', () => {
  // MC1 ~= PP3 identity (~43.1 mm)
  assert.ok(Math.abs(DIGIT_MORPHOMETRY.thumb.mcMm - DIGIT_MORPHOMETRY.middle.ppMm) < 0.2);
  // MC2 > MC3 paradox while MCP3 > MCP2
  assert.ok(DIGIT_MORPHOMETRY.index.mcMm > DIGIT_MORPHOMETRY.middle.mcMm);
  assert.ok(LANDMARKS.middle_mcp.y > LANDMARKS.index_mcp.y);

  // Steep knuckle drop: Index -3 mm, Middle 0, Ring -6.5 mm, Pinky -15 mm
  assert.ok(Math.abs((LANDMARKS.index_mcp.y - LANDMARKS.middle_mcp.y) - -3.0 * MM_TO_SCENE) < 1e-4);
  assert.ok(Math.abs((LANDMARKS.ring_mcp.y - LANDMARKS.middle_mcp.y) - -6.5 * MM_TO_SCENE) < 1e-4);
  assert.ok(Math.abs((LANDMARKS.pinky_mcp.y - LANDMARKS.middle_mcp.y) - -15.0 * MM_TO_SCENE) < 1e-4);

  // Asymmetric distal arch: pinky drops sharply palmarly (+Z) relative to middle apex
  assert.ok(LANDMARKS.pinky_mcp.z > LANDMARKS.index_mcp.z);
  assert.ok(LANDMARKS.index_mcp.z > LANDMARKS.middle_mcp.z);

  // Palmar web edge sits distal to MCP pivot
  for (const spec of FINGER_SPECS) {
    if (spec.name === 'thumb') continue;
    const mcp = LANDMARKS[`${spec.name}_mcp`];
    assert.ok(spec.webPalmarY > mcp.y + 0.8, `${spec.name} web should lie distal to MCP`);
  }
});

test('hand SDF is solid inside palm and fingers, empty outside and between fingers', () => {
  assert.ok(handSDF(0, 4.5, 0) < -0.5, 'Palm center should be solidly inside');
  assert.ok(handSDF(0.58, 14.0, -0.06) < -0.2, 'Middle finger should be solid');
  assert.ok(handSDF(4.6, 6.2, 1.85) < -0.2, 'Thumb should be solid');
  assert.ok(handSDF(0.60, 21.5, 0) > 1.0, 'Above fingertip should be empty space');
  assert.ok(handSDF(1.75, 16.0, 0.05) > 0.1, 'Interdigital gap should remain open');
});

test('analytical SDF normal is unit length and points outward on dorsal palm', () => {
  const n = handSDFNormal(0, 5.0, -1.6);
  const len = Math.hypot(n.x, n.y, n.z);
  assert.ok(Math.abs(len - 1) < 1e-3, `Expected unit normal, got length ${len}`);
  assert.ok(n.z < -0.5, `Dorsal normal should point toward -Z, got ${n.z}`);
});

test('central palm has zero superficial optical vein weight while dorsal surface carries DAG veins', () => {
  const centralPalm = computeVascularAttributes(0.0, 4.5, 1.2, 1.0);
  assert.equal(centralPalm[0], 0, 'Central palm must have zero optical vein weight');
  assert.ok(centralPalm[3] > 0.8, 'Central palm must have high glabrousMask');

  const dorsalArch = computeVascularAttributes(-0.22, 3.65, -1.36, -1.0);
  assert.ok(dorsalArch[0] > 0.25, `Dorsal venous arch should carry visible optical weight, got ${dorsalArch[0]}`);
  assert.ok(dorsalArch[1] > 0.06, `Dorsal venous arch should carry positive caliber, got ${dorsalArch[1]}`);
  assert.equal(dorsalArch[3], 0, 'Dorsal surface must have zero glabrousMask');

  const tipGlomus = computeVascularAttributes(LANDMARKS.middle_tip.x, LANDMARKS.middle_tip.y, LANDMARKS.middle_tip.z, 0.4);
  const forearmGlomus = computeVascularAttributes(0, -4.5, -0.8, -0.9);
  assert.ok(tipGlomus[2] > 0.85, 'Fingertip must carry peak Sucquet-Hoyer glomus mask');
  assert.ok(forearmGlomus[2] < 0.01, 'Forearm must have ~zero glomus mask');
});

test('forearm cuff stays pinned 100% to stationary forearm bone and all weights normalize to 1.0', () => {
  const cuff = computeSkinWeights(0, -4.8, 0);
  assert.equal(cuff.indices[0], 0);
  assert.equal(cuff.weights[0], 1);

  const probes: [number, number, number][] = [
    [0, -2.5, 0],
    [0, 5.0, 1.1],
    [5.1, 7.6, 1.9],
    [2.98, 14.5, 0.02],
    [0.60, 17.5, -0.02],
    [-1.72, 14.2, 0.06],
    [-3.72, 12.2, 0.45],
  ];
  for (const [x, y, z] of probes) {
    const sw = computeSkinWeights(x, y, z);
    const sum = sw.weights[0] + sw.weights[1] + sw.weights[2] + sw.weights[3];
    assert.ok(Math.abs(sum - 1) < 1e-4, `Weights at (${x},${y},${z}) summed to ${sum}`);
    for (const idx of sw.indices) {
      assert.ok(idx >= 0 && idx < BONE_COUNT, `Invalid bone index ${idx}`);
    }
  }
});

test('surface nets mesh builder produces manifold-ready indexed geometry with aVascular attribute', () => {
  const mesh = buildHandMeshData(0.36);
  assert.ok(mesh.vertexCount > 1500, `Expected >1500 verts, got ${mesh.vertexCount}`);
  assert.ok(mesh.triangleCount > 2500, `Expected >2500 tris, got ${mesh.triangleCount}`);
  assert.equal(mesh.positions.length, mesh.vertexCount * 3);
  assert.equal(mesh.normals.length, mesh.vertexCount * 3);
  assert.equal(mesh.skinIndices.length, mesh.vertexCount * 4);
  assert.equal(mesh.skinWeights.length, mesh.vertexCount * 4);
  assert.equal(mesh.zones.length, mesh.vertexCount * 4);
  assert.equal(mesh.vascular.length, mesh.vertexCount * 4);
  for (let i = 0; i < mesh.indices.length; i++) {
    assert.ok(mesh.indices[i] < mesh.vertexCount);
  }
  assert.equal(FINGER_SPECS.length, 5);
});
