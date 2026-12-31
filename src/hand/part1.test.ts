import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PALM_ARCH,
  WRIST_FRAME,
  evaluateDistalArchZ,
  evaluateLongitudinalArchZ,
  computeThumbAutoPronationDeg,
  buildPhalanxOrMCMesh,
} from './osteology';
import {
  TCL_COVERAGE_MM,
  computeConstantVolumeBulge,
  computePulleyBurstForce,
  computeIncompressibleLateralStretch,
  evaluateHGOFiberEnergy,
  createPronyState,
  stepPronyState,
  computeGraysonCompliance,
  computeBucklingWavelengthMm,
  applyJuncturaeTendinumCoupling,
} from './biomechanics';
import {
  DORSAL_VEIN_DAG,
  GLOMUS_DENSITY_PER_CM2,
  computeMurrayParentRadius,
  computeHydrostaticMmHg,
  computeShykoffDistention,
  computeKienleVeinRgbMultiplier,
  sampleDorsalVeinDAG,
} from './vascular';

test('Chapter 1: osteology arches, 11-22-11 wrist frame, auto-pronation, and hourglass/trowel bone meshes', () => {
  assert.ok(Math.abs(WRIST_FRAME.radialHeightMm - 11.5) < 0.5);
  assert.ok(Math.abs(WRIST_FRAME.radialInclinationDeg - 22.0) < 0.5);
  assert.ok(Math.abs(WRIST_FRAME.volarTiltDeg - 11.0) < 0.5);
  assert.ok(WRIST_FRAME.aspectRatio > 1.6 && WRIST_FRAME.aspectRatio < 1.75);

  // Asymmetric distal arch: ulnar drops ~2.2x steeper than radial
  const zRad = evaluateDistalArchZ(1.0);
  const zUln = evaluateDistalArchZ(-1.0);
  assert.ok(zUln / zRad > 2.0 && zUln / zRad < 2.5, `Expected ~2.2x ratio, got ${zUln / zRad}`);
  assert.ok(evaluateLongitudinalArchZ(0.5) < -PALM_ARCH.longitudinalArchCm * 0.9);

  // CMC1 automatic pronation 52 -> 88 deg
  assert.equal(computeThumbAutoPronationDeg(0), 52);
  assert.equal(computeThumbAutoPronationDeg(1), 88);
  assert.ok(computeThumbAutoPronationDeg(0.5) > 65 && computeThumbAutoPronationDeg(0.5) < 75);

  // Hourglass metacarpal mesh: finite coords, waist narrower than distal head
  const mc = buildPhalanxOrMCMesh({ length: 6.4, wBase: 1.16, wShaft: 0.74, wHead: 1.18, kind: 'metacarpal', rings: 16, radialSegs: 16 });
  assert.ok(mc.positions.length > 0 && mc.indices.length > 0);
  for (let i = 0; i < mc.positions.length; i++) assert.ok(Number.isFinite(mc.positions[i]));

  let waistMaxX = 0;
  let headMaxX = 0;
  for (let i = 0; i < mc.positions.length; i += 3) {
    const x = Math.abs(mc.positions[i]);
    const y = mc.positions[i + 1];
    if (y > 2.8 && y < 3.6) waistMaxX = Math.max(waistMaxX, x);
    if (y > 5.0 && y < 5.9) headMaxX = Math.max(headMaxX, x);
  }
  assert.ok(waistMaxX < headMaxX * 0.8, `Expected hourglass waist < 0.8 * head, got ${waistMaxX} vs ${headMaxX}`);

  // Distal trowel ungual tuft mesh: valid finite geometry
  const dp = buildPhalanxOrMCMesh({ length: 1.66, wBase: 0.74, wShaft: 0.44, wHead: 0.58, kind: 'distal' });
  assert.ok(dp.positions.length > 0);
  for (let i = 0; i < dp.positions.length; i++) assert.ok(Number.isFinite(dp.positions[i]));
});

test('Chapters 2 & 3: 7:1 TCL ratio, J=1 bulge, HGO locking, Prony memory, and Biot buckling', () => {
  assert.ok(TCL_COVERAGE_MM.ratio > 6.5 && TCL_COVERAGE_MM.ratio < 7.5);
  assert.ok(computeConstantVolumeBulge(0.85, 0.5) > computeConstantVolumeBulge(1.0, 0.0));
  assert.ok(computePulleyBurstForce(100, Math.PI / 2) > computePulleyBurstForce(100, Math.PI / 6));

  // J = lambda_perp^2 * lambda_c === 1
  const lc = 0.8;
  const lp = computeIncompressibleLateralStretch(lc);
  assert.ok(Math.abs(lp * lp * lc - 1.0) < 1e-6);

  // HGO strictly zero under compression, convexly exponential in tension
  assert.equal(evaluateHGOFiberEnergy(0.85), 0);
  assert.equal(evaluateHGOFiberEnergy(1.0), 0);
  assert.ok(evaluateHGOFiberEnergy(1.2) > evaluateHGOFiberEnergy(1.1) * 3.0);

  // Prony two-time-constant lag & monotonic convergence
  const ps = createPronyState(0);
  stepPronyState(ps, 1.0, 0.05);
  assert.ok(ps.value > 0.2 && ps.value < 0.65);
  for (let i = 0; i < 60; i++) stepPronyState(ps, 1.0, 0.05);
  assert.ok(Math.abs(ps.value - 1.0) < 0.02);

  // Grayson compliance loosens from straight -> flexed
  assert.ok(computeGraysonCompliance(1.4) > computeGraysonCompliance(0.0) * 5);

  // Biot buckling: thin dorsal epidermis yields sub-millimeter/millimeter pleats; thick palmar SC yields macro folds
  const dorsalW = computeBucklingWavelengthMm(0.02, 10, 0.03);
  const palmarW = computeBucklingWavelengthMm(0.22, 10, 0.03);
  assert.ok(palmarW > dorsalW * 8);

  // JT sympathetic drag ordering: pinky > middle > index
  const jt = applyJuncturaeTendinumCoupling(1.0);
  assert.ok(jt.pinkyDrag > jt.middleDrag && jt.middleDrag > jt.indexDrag);
});

test('Chapter 4: Murray Law DAG, Shykoff curve, glomus densities, and Kienle Beer-Lambert attenuation', () => {
  const parentR = computeMurrayParentRadius([0.08, 0.085]);
  assert.ok(parentR > 0.085 && parentR < 0.165);

  // Confirm bottom-up Murray propagation inside DORSAL_VEIN_DAG
  const dmv12 = DORSAL_VEIN_DAG.nodes.m_dmv12;
  assert.ok(dmv12.radiusCm > DORSAL_VEIN_DAG.nodes.t_dmv1.radiusCm);
  assert.ok(DORSAL_VEIN_DAG.nodes.ceph_wrist.radiusCm >= DORSAL_VEIN_DAG.nodes.dva_rad.radiusCm);

  // Sample directly on cephalic snuffbox crossing
  const snuffSample = sampleDorsalVeinDAG(2.18, 1.45);
  assert.ok(snuffSample.heightCm > 0.05 && snuffSample.opticalWeight > 0.35);

  // Hydrostatic pressure & Shykoff monotonicity
  assert.ok(Math.abs(computeHydrostaticMmHg(10) - 7.76) < 0.2);
  const cold = computeShykoffDistention(20, 0.0);
  const warm = computeShykoffDistention(20, 1.0);
  const dependent = computeShykoffDistention(45, 0.5);
  const elevated = computeShykoffDistention(0, 0.5);
  assert.ok(warm > cold, 'Warmth should increase Shykoff distention');
  assert.ok(dependent > elevated, 'Dependent hand should engorge veins relative to elevated');

  // Glomus shunt hierarchy
  assert.ok(GLOMUS_DENSITY_PER_CM2.nailBed > GLOMUS_DENSITY_PER_CM2.fingertipPad);
  assert.equal(GLOMUS_DENSITY_PER_CM2.forearm, 0);

  // Kienle Beer-Lambert: red (660 nm) attenuated most strongly, blue least
  const [ar, ag, ab] = computeKienleVeinRgbMultiplier(0.8, 0.14, 0.8);
  assert.ok(ar < ag && ag < ab && ab <= 1.0);
});
