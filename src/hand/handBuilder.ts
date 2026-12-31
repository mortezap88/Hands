/**
 * Assembles the composite multi-part anatomical 3D hand rig:
 *  - Seamless sculpted SDF SkinnedMesh bound to a 20-bone THREE.Skeleton
 *    with both `aZone` and `aVascular` vertex attributes
 *  - 5 curved keratin fingernail plates parented directly to each distal bone
 *  - Chapter 1.8 Osteology Debug Rig (strictly rigid SE(3) hourglass metacarpals,
 *    bicondylar phalanges, trowel distal ungual tufts, 8 carpal bones, dual thumb
 *    sesamoids, "11-22-11" radius/ulna frame, red eccentric pivots, green scaphoid
 *    tubercle marker!) toggled cleanly for inspection
 *  - Sculpted museum forearm collar & stepped dark plinth grounded on contact shadow
 */

import * as THREE from 'three';
import {
  BONE_DEFS,
  BONE_INDEX_BY_ID,
  FINGER_SPECS,
  LANDMARKS,
  handSDF,
  type BoneId,
  type FingerSpec,
  type Vec3,
} from './anatomy';
import {
  CARPAL_LANDMARKS,
  CARTILAGE_GAP_MM,
  DIGIT_MORPHOMETRY,
  MM_TO_SCENE,
  THUMB_SESAMOIDS,
  buildPhalanxOrMCMesh,
} from './osteology';
import {
  buildHandMeshData as buildHandMeshDataImpl,
  type HandMeshData,
} from './anatomy';
import {
  createHandDeformer,
  evaluateHandDeformation,
  type ContactBuffers,
  type DeformStats,
  type HandDeformer,
} from './deformation';
import type { HandPoseMap } from './kinematics';
import type { HandMaterialBundle } from './materials';

export interface BuiltHandRig {
  root: THREE.Group;
  skinnedMesh: THREE.Mesh;
  nailMeshes: THREE.Mesh[];
  skeletonDebugGroup: THREE.Group;
  bones: THREE.Bone[];
  bonesById: Record<BoneId, THREE.Bone>;
  plinthGroup: THREE.Group;
  meshData: HandMeshData;
  deformer: HandDeformer;
  contactBuffers: ContactBuffers;
  applyPoseDeformation: (pose: HandPoseMap, dt: number) => DeformStats;
  setOsteologyOverlay: (mode: 'off' | 'xray' | 'bones') => void;
  dispose: () => void;
}

/**
 * Generates a solid, closed, softly beveled anatomical fingernail plate
 * whose perimeter skirt embeds cleanly INTO the fingertip flesh.
 */
function buildFingernailGeometry(spec: FingerSpec): THREE.BufferGeometry {
  const b2 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[2]]];
  const tip = spec.tip;

  const axis = new THREE.Vector3(
    tip.x - b2.head.x,
    tip.y - b2.head.y,
    tip.z - b2.head.z,
  ).normalize();

  const dorsal = new THREE.Vector3(spec.nailDir.x, spec.nailDir.y, spec.nailDir.z).normalize();
  const right = new THREE.Vector3().crossVectors(axis, dorsal).normalize();
  const up = new THREE.Vector3().crossVectors(right, axis).normalize();

  const center = new THREE.Vector3(
    b2.head.x * 0.44 + tip.x * 0.56,
    b2.head.y * 0.44 + tip.y * 0.56,
    b2.head.z * 0.44 + tip.z * 0.56,
  );

  const cols = 14;
  const rows = 16;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const halfW = spec.nailWidth * 0.47;
  const len = spec.nailLength * 0.92;
  const skirtDepth = 0.24;

  const stride = cols + 1;
  const topVertCount = (rows + 1) * stride;
  const topPts: THREE.Vector3[] = [];
  const basePts: THREE.Vector3[] = [];

  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    let widthProfile = 1.0;
    if (v < 0.28) {
      const t = (0.28 - v) / 0.28;
      widthProfile = 0.72 + 0.28 * Math.sqrt(Math.max(0, 1 - t * t));
    } else if (v > 0.72) {
      const t = (v - 0.72) / 0.28;
      widthProfile = 0.74 + 0.26 * Math.sqrt(Math.max(0, 1 - t * t));
    } else {
      widthProfile = 0.96 + 0.04 * Math.sin(((v - 0.28) / 0.44) * Math.PI);
    }

    const baseAlong = (v - 0.45) * len;

    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const s = (u - 0.5) * 2.0;
      const across = s * halfW * widthProfile;

      const tipCurve = v > 0.52 ? Math.pow((v - 0.52) / 0.48, 1.5) * (1 - s * s) * (len * 0.14) : 0;
      const cuticleCurve = v < 0.42 ? Math.pow((0.42 - v) / 0.42, 1.5) * (1 - s * s) * (-len * 0.10) : 0;
      const along = baseAlong + tipCurve + cuticleCurve;

      const pBaseX = center.x + axis.x * along + right.x * across;
      const pBaseY = center.y + axis.y * along + right.y * across;
      const pBaseZ = center.z + axis.z * along + right.z * across;

      let surfH = spec.radii[3] * 1.15;
      for (let step = 0; step < 7; step++) {
        const dVal = handSDF(
          pBaseX + up.x * surfH,
          pBaseY + up.y * surfH,
          pBaseZ + up.z * surfH,
        );
        surfH -= dVal * 0.92;
      }

      const cuticleBlend = THREE.MathUtils.smoothstep(v, 0.0, 0.22);
      const sideBlend = 1.0 - Math.pow(Math.abs(s), 2.3);
      const dome = (1 - s * s) * spec.radii[3] * 0.044;
      const longitudinal = Math.sin(v * Math.PI) * 0.015;
      const heightOffset = -0.018 + 0.052 * cuticleBlend * sideBlend + dome + longitudinal;

      const topH = surfH + heightOffset;
      const topPos = new THREE.Vector3(
        pBaseX + up.x * topH - b2.head.x,
        pBaseY + up.y * topH - b2.head.y,
        pBaseZ + up.z * topH - b2.head.z,
      );
      const botPos = new THREE.Vector3(
        topPos.x - up.x * skirtDepth - right.x * (s * 0.06),
        topPos.y - up.y * skirtDepth - right.y * (s * 0.06),
        topPos.z - up.z * skirtDepth - right.z * (s * 0.06),
      );

      topPts.push(topPos);
      basePts.push(botPos);
      positions.push(topPos.x, topPos.y, topPos.z);
      uvs.push(u, v);
    }
  }

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const a = r * stride + c;
      const b = a + 1;
      const d = (r + 1) * stride + c;
      const e = d + 1;
      indices.push(a, d, b, b, d, e);
    }
  }

  const topGeo = new THREE.BufferGeometry();
  topGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  topGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  topGeo.setIndex(indices);
  topGeo.computeVertexNormals();

  const topNormalsArr = topGeo.attributes.normal.array as Float32Array;
  let align = 0;
  for (let i = 0; i < topVertCount * 3; i += 3) {
    align += topNormalsArr[i] * up.x + topNormalsArr[i + 1] * up.y + topNormalsArr[i + 2] * up.z;
  }
  const topIdx = topGeo.index!.array as Uint16Array | Uint32Array;
  if (align < 0) {
    for (let i = 0; i < topIdx.length; i += 3) {
      const tmp = topIdx[i + 1];
      topIdx[i + 1] = topIdx[i + 2];
      topIdx[i + 2] = tmp;
    }
    topGeo.index!.needsUpdate = true;
    topGeo.computeVertexNormals();
  }
  const cleanTopNormals = Array.from(topGeo.attributes.normal.array as Float32Array);
  topGeo.dispose();

  const finalPositions = [...positions];
  const finalNormals = [...cleanTopNormals];
  const finalUvs = [...uvs];
  const finalIndices = Array.from(topIdx);

  const pushSkirtVert = (p: THREE.Vector3, n: THREE.Vector3, u: number, v: number): number => {
    const id = finalPositions.length / 3;
    finalPositions.push(p.x, p.y, p.z);
    finalNormals.push(n.x, n.y, n.z);
    finalUvs.push(u, v);
    return id;
  };

  const addDecoupledSkirtQuad = (i0: number, i1: number) => {
    const t0 = topPts[i0];
    const t1 = topPts[i1];
    const b0 = basePts[i0];
    const b1 = basePts[i1];
    const edge = new THREE.Vector3().subVectors(t1, t0);
    const down = new THREE.Vector3().subVectors(b0, t0);
    const nWall = new THREE.Vector3().crossVectors(edge, down).normalize();
    const midOut = new THREE.Vector3(
      t0.x + t1.x - (center.x - b2.head.x) * 2,
      t0.y + t1.y - (center.y - b2.head.y) * 2,
      t0.z + t1.z - (center.z - b2.head.z) * 2,
    );
    if (nWall.dot(midOut) < 0) nWall.negate();

    const u0 = uvs[i0 * 2];
    const v0 = uvs[i0 * 2 + 1];
    const u1 = uvs[i1 * 2];
    const v1 = uvs[i1 * 2 + 1];

    const vA = pushSkirtVert(t0, nWall, u0, v0);
    const vB = pushSkirtVert(t1, nWall, u1, v1);
    const vC = pushSkirtVert(b0, nWall, u0, v0);
    const vD = pushSkirtVert(b1, nWall, u1, v1);
    finalIndices.push(vA, vB, vC, vB, vD, vC);
  };

  for (let c = 0; c < cols; c++) {
    addDecoupledSkirtQuad(c + 1, c);
    const tr = rows * stride;
    addDecoupledSkirtQuad(tr + c, tr + c + 1);
  }
  for (let r = 0; r < rows; r++) {
    addDecoupledSkirtQuad(r * stride, (r + 1) * stride);
    addDecoupledSkirtQuad((r + 1) * stride + cols, r * stride + cols);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(finalPositions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(finalNormals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(finalUvs, 2));
  geo.setIndex(finalIndices);
  return geo;
}

/**
 * Helper to create a rigid hourglass/bicondylar/trowel bone mesh oriented from `from` -> `to`,
 * leaving a realistic 1.25 mm hyaline cartilage gap between articulating bones.
 */
function buildOrientedBoneMesh(
  from: Vec3,
  to: Vec3,
  wBase: number,
  wShaft: number,
  wHead: number,
  kind: 'metacarpal' | 'phalanx' | 'distal',
  ulnarBias: number,
  material: THREE.Material,
  disposables: THREE.BufferGeometry[],
): THREE.Mesh {
  const dir = new THREE.Vector3(to.x - from.x, to.y - from.y, to.z - from.z);
  const fullLen = dir.length();
  const gap = CARTILAGE_GAP_MM * MM_TO_SCENE;
  const boneLen = Math.max(0.6, fullLen - gap);
  dir.normalize();

  const pure = buildPhalanxOrMCMesh({
    length: boneLen,
    wBase,
    wShaft,
    wHead,
    kind,
    ulnarBias,
    rings: 16,
    radialSegs: 16,
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pure.positions, 3));
  geo.setIndex(new THREE.BufferAttribute(pure.indices, 1));
  geo.computeVertexNormals();
  disposables.push(geo);

  const mesh = new THREE.Mesh(geo, material);
  mesh.position.set(from.x + dir.x * (gap * 0.5), from.y + dir.y * (gap * 0.5), from.z + dir.z * (gap * 0.5));
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  return mesh;
}

/**
 * Chapter 1.8 — Rigid 27-Bone Osteology Rig parented straight to the THREE.Skeleton.
 * Includes:
 *  - 8 carpal masonry bones (scaphoid tubercle green marker, pisiform, trapezium, capitate, hamate)
 *  - 5 hourglass metacarpals with apex-dorsal CORA camber & eccentric MCP cams
 *  - 14 asymmetric bicondylar phalanges & trowel-shaped distal ungual tufts
 *  - Dual thumb sesamoids hugging palmar MCP1
 *  - Tilted "11-22-11" distal radius & ulna bones + red eccentric joint pivot spheres!
 */
function buildOsteologyDebugRig(
  bonesById: Record<BoneId, THREE.Bone>,
  disposables: THREE.BufferGeometry[],
  matDisposables: THREE.Material[],
): THREE.Group {
  const rootDebug = new THREE.Group();
  rootDebug.name = 'OsteologyDebugRig';

  const boneMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#e6dfd3'),
    roughness: 0.62,
    metalness: 0.04,
  });
  const pivotMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#d64545'),
    roughness: 0.35,
    emissive: new THREE.Color('#5a1414'),
  });
  const scaphoidMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#2fb86f'),
    roughness: 0.35,
    emissive: new THREE.Color('#0f4a2a'),
  });
  const sesamoidMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#d4b46b'),
    roughness: 0.45,
  });
  matDisposables.push(boneMat, pivotMat, scaphoidMat, sesamoidMat);

  const attachLocal = (boneId: BoneId, child: THREE.Object3D) => {
    const def = BONE_DEFS[BONE_INDEX_BY_ID[boneId]];
    child.position.x -= def.head.x;
    child.position.y -= def.head.y;
    child.position.z -= def.head.z;
    bonesById[boneId].add(child);
  };

  // Forearm radius & ulna ("11-22-11" tilted wrist frame!)
  const radiusBone = buildOrientedBoneMesh(
    { x: 1.12, y: -5.2, z: -0.10 },
    { x: 1.48, y: 0.62, z: -0.18 },
    1.18, 0.92, 1.88, 'metacarpal', 0, boneMat, disposables,
  );
  const ulnaBone = buildOrientedBoneMesh(
    { x: -1.35, y: -5.2, z: -0.22 },
    { x: -1.96, y: -0.28, z: -0.52 },
    0.88, 0.68, 1.12, 'metacarpal', 0, boneMat, disposables,
  );
  attachLocal('forearm', radiusBone);
  attachLocal('forearm', ulnaBone);

  // 8 Carpal masonry bones (attached rigidly to palm frame)
  const carpalGeo = new THREE.SphereGeometry(0.46, 12, 10);
  disposables.push(carpalGeo);
  const carpalEntries: [Vec3, [number, number, number], THREE.Material][] = [
    [CARPAL_LANDMARKS.capitate, [1.05, 1.35, 0.95], boneMat],
    [CARPAL_LANDMARKS.scaphoidTubercle, [0.95, 0.95, 0.92], scaphoidMat], // GREEN convergence marker!
    [CARPAL_LANDMARKS.lunate, [0.95, 0.85, 0.82], boneMat],
    [CARPAL_LANDMARKS.triquetrum, [0.85, 0.78, 0.78], boneMat],
    [CARPAL_LANDMARKS.pisiform, [0.78, 0.72, 0.76], boneMat],
    [CARPAL_LANDMARKS.trapezium, [1.08, 0.92, 1.04], boneMat],
    [CARPAL_LANDMARKS.trapezoid, [0.86, 0.84, 0.84], boneMat],
    [CARPAL_LANDMARKS.hamate, [0.98, 1.08, 0.92], boneMat],
  ];
  for (const [pos, scale, mat] of carpalEntries) {
    const m = new THREE.Mesh(carpalGeo, mat);
    m.position.set(pos.x, pos.y, pos.z);
    m.scale.set(...scale);
    attachLocal('palm', m);
  }

  // Fixed metacarpals MC2 & MC3 (central axial girder)
  const mc2 = buildOrientedBoneMesh(
    CARPAL_LANDMARKS.trapezoid, LANDMARKS.index_mcp,
    1.10, 0.72, 1.12, 'metacarpal', 0.14, boneMat, disposables,
  );
  const mc3 = buildOrientedBoneMesh(
    CARPAL_LANDMARKS.capitate, LANDMARKS.middle_mcp,
    1.16, 0.76, 1.18, 'metacarpal', 0.10, boneMat, disposables,
  );
  attachLocal('palm', mc2);
  attachLocal('palm', mc3);

  // Dynamic cupping metacarpals MC4 & MC5 (childed to ring_cmc & pinky_cmc!)
  const mc4 = buildOrientedBoneMesh(
    LANDMARKS.ring_cmc, LANDMARKS.ring_mcp,
    1.04, 0.68, 1.04, 'metacarpal', -0.10, boneMat, disposables,
  );
  const mc5 = buildOrientedBoneMesh(
    LANDMARKS.pinky_cmc, LANDMARKS.pinky_mcp,
    0.92, 0.60, 0.92, 'metacarpal', -0.14, boneMat, disposables,
  );
  attachLocal('ring_cmc', mc4);
  attachLocal('pinky_cmc', mc5);

  // Independent MC1 thumb shaft
  const mc1 = buildOrientedBoneMesh(
    LANDMARKS.thumb_cmc, LANDMARKS.thumb_mcp,
    1.36, 0.94, 1.28, 'metacarpal', 0, boneMat, disposables,
  );
  attachLocal('thumb_cmc', mc1);

  // Dual palmar thumb sesamoids hugging MCP1
  const sesGeo = new THREE.SphereGeometry(THUMB_SESAMOIDS.radial.radiusCm, 10, 8);
  disposables.push(sesGeo);
  for (const s of [THUMB_SESAMOIDS.radial, THUMB_SESAMOIDS.ulnar]) {
    const sm = new THREE.Mesh(sesGeo, sesamoidMat);
    sm.position.set(
      LANDMARKS.thumb_mcp.x + s.offset.x,
      LANDMARKS.thumb_mcp.y + s.offset.y,
      LANDMARKS.thumb_mcp.z + s.offset.z,
    );
    attachLocal('thumb_cmc', sm);
  }

  // All 14 phalanges & red eccentric pivot markers
  const pivotGeo = new THREE.SphereGeometry(0.18, 10, 8);
  disposables.push(pivotGeo);

  for (const spec of FINGER_SPECS) {
    const morph = DIGIT_MORPHOMETRY[spec.name];
    const b0 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[0]]];
    const b1 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[1]]];
    const b2 = BONE_DEFS[BONE_INDEX_BY_ID[spec.bones[2]]];
    const baseW = 1.02 * morph.breadthScale;

    if (spec.name === 'thumb') {
      const pp1 = buildOrientedBoneMesh(b1.head, b2.head, baseW * 1.0, baseW * 0.68, baseW * 0.92, 'phalanx', 0, boneMat, disposables);
      const dp1 = buildOrientedBoneMesh(b2.head, { x: spec.tip.x, y: spec.tip.y - 0.12, z: spec.tip.z }, baseW * 0.88, baseW * 0.56, baseW * 0.78, 'distal', 0, boneMat, disposables);
      attachLocal('thumb_mcp', pp1);
      attachLocal('thumb_ip', dp1);
    } else {
      const pp = buildOrientedBoneMesh(b0.head, b1.head, baseW * 1.02, baseW * 0.66, baseW * 0.88, 'phalanx', morph.ulnarCondyleBias, boneMat, disposables);
      const mp = buildOrientedBoneMesh(b1.head, b2.head, baseW * 0.88, baseW * 0.58, baseW * 0.76, 'phalanx', morph.ulnarCondyleBias, boneMat, disposables);
      const dp = buildOrientedBoneMesh(b2.head, { x: spec.tip.x, y: spec.tip.y - 0.28, z: spec.tip.z }, baseW * 0.74, baseW * 0.44, baseW * 0.58, 'distal', morph.ulnarCondyleBias, boneMat, disposables);
      attachLocal(spec.bones[0], pp);
      attachLocal(spec.bones[1], mp);
      attachLocal(spec.bones[2], dp);
    }

    // Red eccentric pivot markers at every true joint hinge center
    for (const bid of spec.bones) {
      const pm = new THREE.Mesh(pivotGeo, pivotMat);
      const def = BONE_DEFS[BONE_INDEX_BY_ID[bid]];
      pm.position.set(def.head.x, def.head.y, def.head.z);
      attachLocal(bid, pm);
    }
  }

  return rootDebug;
}

/**
 * Builds the museum wrist cuff collar gripping the 1.68:1 ovoid forearm snugly.
 */
function buildMuseumPlinth(materials: HandMaterialBundle): {
  group: THREE.Group;
  geometries: THREE.BufferGeometry[];
} {
  const group = new THREE.Group();
  const geometries: THREE.BufferGeometry[] = [];

  const collarPoints = [
    new THREE.Vector2(0.0, -5.92),
    new THREE.Vector2(2.68, -5.92),
    new THREE.Vector2(2.86, -5.72),
    new THREE.Vector2(2.88, -4.92),
    new THREE.Vector2(2.74, -4.72),
    new THREE.Vector2(2.44, -4.72),
    new THREE.Vector2(2.34, -5.18),
    new THREE.Vector2(0.0, -5.18),
  ];
  const collarGeo = new THREE.LatheGeometry(collarPoints, 56);
  collarGeo.scale(1.04, 1.0, 0.62);
  collarGeo.computeVertexNormals();
  geometries.push(collarGeo);

  const collarMesh = new THREE.Mesh(collarGeo, materials.collarMaterial);
  collarMesh.position.set(0, 0.02, -0.14);
  collarMesh.castShadow = true;
  collarMesh.receiveShadow = true;
  group.add(collarMesh);

  const stemPoints = [
    new THREE.Vector2(0.0, -7.8),
    new THREE.Vector2(1.45, -7.8),
    new THREE.Vector2(1.45, -6.5),
    new THREE.Vector2(2.15, -5.78),
  ];
  const stemGeo = new THREE.LatheGeometry(stemPoints, 40);
  stemGeo.scale(1.02, 1.0, 0.88);
  geometries.push(stemGeo);
  const stemMesh = new THREE.Mesh(stemGeo, materials.plinthMaterial);
  stemMesh.position.set(0, 0, -0.22);
  stemMesh.castShadow = true;
  stemMesh.receiveShadow = true;
  group.add(stemMesh);

  const plinthPoints = [
    new THREE.Vector2(0.0, -9.1),
    new THREE.Vector2(7.6, -9.1),
    new THREE.Vector2(7.72, -8.92),
    new THREE.Vector2(7.72, -8.05),
    new THREE.Vector2(7.45, -7.82),
    new THREE.Vector2(0.0, -7.82),
  ];
  const plinthGeo = new THREE.LatheGeometry(plinthPoints, 64);
  geometries.push(plinthGeo);
  const plinthMesh = new THREE.Mesh(plinthGeo, materials.plinthMaterial);
  plinthMesh.position.set(0, 0, -0.18);
  plinthMesh.receiveShadow = true;
  plinthMesh.castShadow = true;
  group.add(plinthMesh);

  const ringGeo = new THREE.TorusGeometry(7.22, 0.06, 12, 72);
  ringGeo.rotateX(Math.PI / 2);
  geometries.push(ringGeo);
  const ringMesh = new THREE.Mesh(ringGeo, materials.collarMaterial);
  ringMesh.position.set(0, -7.81, -0.18);
  group.add(ringMesh);

  const shadowGeo = new THREE.PlaneGeometry(24, 24);
  shadowGeo.rotateX(-Math.PI / 2);
  geometries.push(shadowGeo);
  const shadowMesh = new THREE.Mesh(shadowGeo, materials.shadowMaterial);
  shadowMesh.position.set(0, -9.12, -0.18);
  group.add(shadowMesh);

  return { group, geometries };
}

/**
 * Build the complete rigged living hand group with seamless skin, nails,
 * rigid osteology debug rig, and museum plinth.
 */
export function buildHandRig(materials: HandMaterialBundle, sdfStep = 0.24): BuiltHandRig {
  const disposables: THREE.BufferGeometry[] = [];
  const matDisposables: THREE.Material[] = [];

  // Dynamically build the C² Taubin-faired SDF mesh with full deformation metadata
  const meshData = buildHandMeshDataImpl(sdfStep);
  const deformer = createHandDeformer(meshData);
  const posWork = new Float32Array(meshData.positions);
  const normWork = new Float32Array(meshData.normals);
  const contactWork = new Float32Array(meshData.vertexCount * 2);
  const contactBuffers: ContactBuffers = {
    positions: posWork,
    normals: normWork,
    contactAttr: contactWork,
  };

  const posAttr = new THREE.BufferAttribute(posWork, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(normWork, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);
  const contactAttr = new THREE.BufferAttribute(contactWork, 2);
  contactAttr.setUsage(THREE.DynamicDrawUsage);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', posAttr);
  geometry.setAttribute('normal', normAttr);
  geometry.setAttribute('aRestPos', new THREE.BufferAttribute(meshData.positions, 3));
  geometry.setAttribute('aRestNormal', new THREE.BufferAttribute(meshData.normals, 3));
  geometry.setAttribute('aContact', contactAttr);
  geometry.setAttribute('uv', new THREE.BufferAttribute(meshData.uvs, 2));
  geometry.setAttribute('aZone', new THREE.BufferAttribute(meshData.zones, 4));
  geometry.setAttribute('aVascular', new THREE.BufferAttribute(meshData.vascular, 4));
  geometry.setIndex(new THREE.BufferAttribute(meshData.indices, 1));
  geometry.computeBoundingSphere();
  geometry.computeBoundingBox();
  disposables.push(geometry);

  // Construct 20-bone THREE.Bone hierarchy (for rigid nails & osteology X-Ray/Bones overlay!)
  const bones: THREE.Bone[] = [];
  const bonesById = {} as Record<BoneId, THREE.Bone>;
  for (const def of BONE_DEFS) {
    const bone = new THREE.Bone();
    bone.name = def.id;
    bone.position.set(def.localOffset.x, def.localOffset.y, def.localOffset.z);
    bones.push(bone);
    bonesById[def.id] = bone;
    if (def.parentIndex >= 0) {
      bones[def.parentIndex].add(bone);
    }
  }

  // Unified Vol II CPU-deformed Mesh (true post-contact area-weighted smooth normals + Hybrid DQS/LBS!)
  const skinnedMesh = new THREE.Mesh(geometry, materials.skinMaterial);
  skinnedMesh.name = 'LivingHandSkin';
  skinnedMesh.castShadow = true;
  skinnedMesh.receiveShadow = true;
  skinnedMesh.frustumCulled = false;

  const root = new THREE.Group();
  root.name = 'ManusSculptureRoot';
  root.add(bones[0]);
  root.add(skinnedMesh);
  root.updateMatrixWorld(true);

  const applyPoseDeformation = (pose: HandPoseMap, dt: number): DeformStats => {
    const stats = evaluateHandDeformation(meshData, deformer, pose, contactBuffers, dt);
    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
    contactAttr.needsUpdate = true;
    return stats;
  };

  // Attach 5 anatomically fitted glossy keratin fingernails to each distal bone
  const nailMeshes: THREE.Mesh[] = [];
  for (const spec of FINGER_SPECS) {
    const distalBone = bonesById[spec.bones[2]];
    const nailGeo = buildFingernailGeometry(spec);
    disposables.push(nailGeo);

    const nailMesh = new THREE.Mesh(nailGeo, materials.nailMaterial);
    nailMesh.name = `Nail_${spec.name}`;
    nailMesh.castShadow = true;
    nailMesh.receiveShadow = true;
    distalBone.add(nailMesh);
    nailMeshes.push(nailMesh);
  }

  // Build Chapter 1.8 Osteology Debug Rig (initially hidden)
  const skeletonDebugGroup = buildOsteologyDebugRig(bonesById, disposables, matDisposables);
  const toggleBoneVisibility = (visible: boolean) => {
    bones[0].traverse((obj) => {
      if (obj instanceof THREE.Mesh && !obj.name.startsWith('Nail_')) {
        obj.visible = visible;
      }
    });
  };
  toggleBoneVisibility(false);

  const setOsteologyOverlay = (mode: 'off' | 'xray' | 'bones') => {
    if (mode === 'off') {
      toggleBoneVisibility(false);
      skinnedMesh.visible = true;
      materials.skinMaterial.transparent = false;
      materials.skinMaterial.opacity = 1.0;
      materials.skinMaterial.depthWrite = true;
      materials.skinMaterial.needsUpdate = true;
      for (const nm of nailMeshes) nm.visible = true;
    } else if (mode === 'xray') {
      toggleBoneVisibility(true);
      skinnedMesh.visible = true;
      materials.skinMaterial.transparent = true;
      materials.skinMaterial.opacity = 0.28;
      materials.skinMaterial.depthWrite = false;
      materials.skinMaterial.needsUpdate = true;
      for (const nm of nailMeshes) nm.visible = true;
    } else {
      toggleBoneVisibility(true);
      skinnedMesh.visible = false;
      materials.skinMaterial.transparent = false;
      materials.skinMaterial.opacity = 1.0;
      materials.skinMaterial.depthWrite = true;
      for (const nm of nailMeshes) nm.visible = false;
    }
  };

  const { group: plinthGroup, geometries: plinthGeos } = buildMuseumPlinth(materials);
  disposables.push(...plinthGeos);

  root.add(plinthGroup);
  root.add(skeletonDebugGroup);
  root.position.set(-0.35, -5.6, 0);

  return {
    root,
    skinnedMesh,
    nailMeshes,
    skeletonDebugGroup,
    bones,
    bonesById,
    plinthGroup,
    meshData,
    deformer,
    contactBuffers,
    applyPoseDeformation,
    setOsteologyOverlay,
    dispose: () => {
      for (const g of disposables) g.dispose();
      for (const m of matDisposables) m.dispose();
    },
  };
}

export const buildHandRigSync = buildHandRig;
