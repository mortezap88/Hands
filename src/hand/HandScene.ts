/**
 * Self-contained Three.js studio scene controller for the living 3D hand.
 * Handles renderer setup, software-WebGL detection & frame pacing, RoomEnvironment
 * studio reflections, warm/cool 3-point + backlit SSS lighting moods, smooth
 * camera presets, pointer gaze tracking, and living cardiac/respiratory animation.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { BONE_DEFS, type BoneId } from './anatomy';
import {
  computeBoneLocalQuat,
  damp,
  evaluateTargetPose,
  sampleCardiacPulse,
  validateThumbFlexionSigns,
  type FingerOverrides,
  type GestureId,
} from './kinematics';
import { createSkinTextureSet, type SkinTextureSet } from './skinTextures';
import {
  createHandMaterials,
  type FinishMode,
  type HandMaterialBundle,
  type SkinToneId,
} from './materials';
import { buildHandRig, type BuiltHandRig } from './handBuilder';
import {
  createPronyState,
  evaluateRawDrivers,
  stepPronyState,
  type PronyState,
} from './biomechanics';
import { computeHydrostaticMmHg, computeShykoffDistention } from './vascular';

export type LightingMoodId = 'studio' | 'backlight' | 'daylight';
export type CameraPresetId = 'front' | 'back' | 'profile' | 'nails' | 'distal';
export type OsteologyOverlayMode = 'off' | 'xray' | 'bones';

export interface SceneControlState {
  gesture: GestureId;
  skinTone: SkinToneId;
  finish: FinishMode;
  lighting: LightingMoodId;
  cameraPreset: CameraPresetId;
  bpm: number;
  followCursor: boolean;
  fingerOverrides: FingerOverrides;
  osteologyOverlay: OsteologyOverlayMode;
  venousEngorgement: number;
  handTemperature: number;
}

interface CameraPreset {
  pos: [number, number, number];
  target: [number, number, number];
}

const CAMERA_PRESETS: Record<CameraPresetId, CameraPreset> = {
  // Classic 3/4 gallery portrait showing full hand, wrist collar & museum plinth cleanly above dock
  front: { pos: [14.5, 2.5, 65.0], target: [0.3, -2.6, 0.0] },
  // Dorsal view highlighting metacarpal tendons, knuckles, Murray veins & fingernails
  back: { pos: [-13.5, 2.5, -65.0], target: [0.2, -2.6, 0.0] },
  // Sculptural side profile showing palmar arch, 42 deg webs & fingertip curves
  profile: { pos: [62.0, 2.6, 10.0], target: [0.4, -2.6, 0.2] },
  // Intimate macro close-up of dorsal distal fingertips, lunula & keratin nails
  nails: { pos: [0.1, 9.6, -18.5], target: [0.1, 8.9, -0.2] },
  // End-on distal view inspecting asymmetric dorsal knuckle rainbow & 45-60 deg thumbnail
  distal: { pos: [0.2, 41.0, 6.2], target: [0.1, 1.6, 0.0] },
};

interface LightingMoodConfig {
  bg: string;
  fog: string;
  exposure: number;
  hemiSky: string;
  hemiGround: string;
  hemiInt: number;
  keyColor: string;
  keyInt: number;
  keyPos: [number, number, number];
  fillColor: string;
  fillInt: number;
  fillPos: [number, number, number];
  rimColor: string;
  rimInt: number;
  rimPos: [number, number, number];
  envInt: number;
  plinthColor: string;
  collarColor: string;
  shadowOpacity: number;
  sssBoost: number;
}

const LIGHTING_MOODS: Record<LightingMoodId, LightingMoodConfig> = {
  studio: {
    bg: '#131114',
    fog: '#131114',
    exposure: 0.98,
    hemiSky: '#98aac4',
    hemiGround: '#32221e',
    hemiInt: 0.55,
    keyColor: '#ffecd5',
    keyInt: 2.05,
    keyPos: [20, 20, 18],
    fillColor: '#8ba4ca',
    fillInt: 0.62,
    fillPos: [-22, 6, 14],
    rimColor: '#ffb385',
    rimInt: 1.95,
    rimPos: [-12, 14, -22],
    envInt: 0.42,
    plinthColor: '#2a262c',
    collarColor: '#7a695b',
    shadowOpacity: 0.72,
    sssBoost: 0.95,
  },
  backlight: {
    bg: '#160f0d',
    fog: '#160f0d',
    exposure: 1.02,
    hemiSky: '#7d8ba8',
    hemiGround: '#4a261c',
    hemiInt: 0.36,
    keyColor: '#ffd4b0',
    keyInt: 1.05,
    keyPos: [16, 16, 16],
    fillColor: '#6f85a8',
    fillInt: 0.38,
    fillPos: [-18, 4, 10],
    rimColor: '#ff7038',
    rimInt: 3.85,
    rimPos: [0, 12, -22],
    envInt: 0.30,
    plinthColor: '#231b19',
    collarColor: '#7a5d48',
    shadowOpacity: 0.78,
    sssBoost: 1.85,
  },
  daylight: {
    bg: '#e5e1db',
    fog: '#e5e1db',
    exposure: 0.92,
    hemiSky: '#f4f6fa',
    hemiGround: '#a89c8f',
    hemiInt: 0.85,
    keyColor: '#fff5e6',
    keyInt: 1.85,
    keyPos: [18, 26, 18],
    fillColor: '#bfd2e8',
    fillInt: 0.65,
    fillPos: [-22, 10, 14],
    rimColor: '#ffeed9',
    rimInt: 1.25,
    rimPos: [-10, 16, -20],
    envInt: 0.56,
    plinthColor: '#c9c2b8',
    collarColor: '#7e7267',
    shadowOpacity: 0.36,
    sssBoost: 0.60,
  },
};

function detectSoftwareGl(): boolean {
  try {
    const probeCanvas = document.createElement('canvas');
    const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

export class HandSceneController {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private isSoftwareGl: boolean;

  private textures: SkinTextureSet;
  private materials: HandMaterialBundle;
  private rig: BuiltHandRig;

  private hemiLight: THREE.HemisphereLight;
  private keyLight: THREE.DirectionalLight;
  private fillLight: THREE.DirectionalLight;
  private rimLight: THREE.DirectionalLight;

  private state: SceneControlState;
  private currentJointAngles: Record<BoneId, { x: number; y: number; z: number }>;

  private pointerTarget = { x: 0, y: 0 };
  private pointerSmooth = { x: 0, y: 0 };

  private cameraTransition: {
    active: boolean;
    goalPos: THREE.Vector3;
    goalTarget: THREE.Vector3;
  } = {
    active: false,
    goalPos: new THREE.Vector3(),
    goalTarget: new THREE.Vector3(),
  };

  private frameId = 0;
  private isDisposed = false;
  private clockStart = performance.now();
  private lastTickTime = performance.now();
  private pulseCallback?: (pulse: number) => void;
  private onContextLost?: () => void;
  private onContextRestored?: () => void;
  private baseSssStrength = 0.82;
  private pronyDrivers: {
    thenar: PronyState;
    fdi: PronyState;
    epl: PronyState;
    eip: PronyState;
    grip: PronyState;
    pleat: PronyState;
    natatory: PronyState;
  } = {
    thenar: createPronyState(0.15),
    fdi: createPronyState(0.1),
    epl: createPronyState(0.15),
    eip: createPronyState(0.0),
    grip: createPronyState(0.1),
    pleat: createPronyState(0.75),
    natatory: createPronyState(0.2),
  };

  constructor(
    container: HTMLElement,
    initialState: SceneControlState,
    callbacks?: {
      onPulseSample?: (pulse: number) => void;
      onContextLost?: () => void;
      onContextRestored?: () => void;
    },
  ) {
    this.container = container;
    this.state = { ...initialState };
    this.pulseCallback = callbacks?.onPulseSample;
    this.onContextLost = callbacks?.onContextLost;
    this.onContextRestored = callbacks?.onContextRestored;

    this.isSoftwareGl = detectSoftwareGl();

    // Renderer configured for ACES Filmic skin tone fidelity
    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.setPixelRatio(
      this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2),
    );
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);
    this.renderer.setSize(width, height);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.setAttribute('data-testid', 'hand-canvas');
    container.appendChild(this.renderer.domElement);

    // Scene & Studio Environment Map (RoomEnvironment works on GPU and software WebGL alike)
    this.scene = new THREE.Scene();
    const pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = envTex;
    this.scene.environmentIntensity = 0.62;
    pmremGenerator.dispose();

    // Camera framed comfortably around the hand & plinth
    const startPreset = CAMERA_PRESETS[initialState.cameraPreset];
    this.camera = new THREE.PerspectiveCamera(34, width / height, 0.5, 180);
    this.camera.position.set(...startPreset.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...startPreset.target);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.065;
    this.controls.minDistance = 8.5;
    this.controls.maxDistance = 88;
    this.controls.maxPolarAngle = Math.PI * 0.72;
    this.controls.minPolarAngle = Math.PI * 0.12;
    this.controls.enablePan = false;
    this.controls.update();

    // Cancel camera preset glide as soon as the user manually orbits
    this.controls.addEventListener('start', this.handleControlStart);

    // Warm/Cool 3-Point Studio Lighting Rig + SSS Backlight Rim
    this.hemiLight = new THREE.HemisphereLight('#a8b8d0', '#3d2c28', 0.72);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight('#ffeed9', 2.35);
    this.keyLight.position.set(18, 22, 22);
    this.keyLight.castShadow = !this.isSoftwareGl;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.radius = 4;
    this.keyLight.shadow.camera.near = 10;
    this.keyLight.shadow.camera.far = 62;
    this.keyLight.shadow.camera.left = -13;
    this.keyLight.shadow.camera.right = 13;
    this.keyLight.shadow.camera.top = 15;
    this.keyLight.shadow.camera.bottom = -13;
    this.keyLight.shadow.bias = -0.0004;
    this.keyLight.shadow.normalBias = 0.085;
    this.scene.add(this.keyLight);

    this.fillLight = new THREE.DirectionalLight('#9fb6d8', 0.92);
    this.fillLight.position.set(-20, 6, 16);
    this.scene.add(this.fillLight);

    this.rimLight = new THREE.DirectionalLight('#ffbe94', 2.25);
    this.rimLight.position.set(-10, 14, -22);
    this.scene.add(this.rimLight);

    // Procedural Textures, PBR Materials & Sculpted SDF Skinned Hand
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.textures = createSkinTextureSet(maxAniso);
    this.materials = createHandMaterials(this.textures);

    // Use crisp 0.24 cm voxel sculpting for silky-smooth organic curvature
    this.rig = buildHandRig(this.materials, 0.24);
    this.scene.add(this.rig.root);

    // Vol II Ch 2.1: Startup thumb flexion sign-guard assertion
    const signChecks = validateThumbFlexionSigns();
    for (const sc of signChecks) {
      if (!sc.passed) {
        console.warn(`[Manus] Thumb flexion sign check failed on ${sc.boneId} (dot=${sc.dotVal.toFixed(3)})`);
      }
    }

    // Seed initial joint pose directly using true gimbal-free quaternions
    const initialPose = evaluateTargetPose(
      initialState.gesture,
      0.0,
      0.2,
      0,
      0,
      initialState.fingerOverrides,
    );
    this.currentJointAngles = {} as Record<BoneId, { x: number; y: number; z: number }>;
    for (const b of BONE_DEFS) {
      const p = initialPose[b.id];
      this.currentJointAngles[b.id] = { x: p.x, y: p.y, z: p.z };
      this.applyBonePose(b.id, p.x, p.y, p.z);
    }
    this.rig.applyPoseDeformation(this.currentJointAngles, 0.0);

    // Apply initial skin tone, finish, osteology overlay, and studio lighting mood
    this.applySkinAndLighting(initialState.skinTone, initialState.finish, initialState.lighting);
    this.rig.setOsteologyOverlay(initialState.osteologyOverlay);

    // Pre-warm shaders on GPU devices (skipped on software WebGL to avoid stall)
    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    // Listeners
    window.addEventListener('resize', this.handleResize);
    window.addEventListener('pointermove', this.handlePointerMove, { passive: true });
    this.renderer.domElement.addEventListener('webglcontextlost', this.handleContextLost);
    this.renderer.domElement.addEventListener('webglcontextrestored', this.handleContextRestored);

    // Start living animation loop
    this.tick();
  }

  private handleControlStart = () => {
    this.cameraTransition.active = false;
  };

  /** Apply anatomical gimbal-free quaternion (matches kinematics.ts & deformation.ts identically). */
  private applyBonePose(id: BoneId, flex: number, twist: number, abduct: number) {
    const bone = this.rig.bonesById[id];
    if (!bone) return;
    const q = computeBoneLocalQuat(id, { x: flex, y: twist, z: abduct });
    bone.quaternion.set(q.x, q.y, q.z, q.w);
  }

  private handleResize = () => {
    if (this.isDisposed) return;
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  };

  private handlePointerMove = (e: PointerEvent) => {
    if (!this.state.followCursor) return;
    const nx = (e.clientX / Math.max(window.innerWidth, 1)) * 2 - 1;
    const ny = (e.clientY / Math.max(window.innerHeight, 1)) * 2 - 1;
    this.pointerTarget.x = Math.max(-1, Math.min(1, nx));
    this.pointerTarget.y = Math.max(-1, Math.min(1, ny));
  };

  private handleContextLost = (e: Event) => {
    e.preventDefault();
    this.onContextLost?.();
  };

  private handleContextRestored = () => {
    this.onContextRestored?.();
  };

  public updateState(next: SceneControlState) {
    const prev = this.state;
    this.state = {
      ...next,
      fingerOverrides: { ...next.fingerOverrides },
    };

    if (
      next.skinTone !== prev.skinTone ||
      next.finish !== prev.finish ||
      next.lighting !== prev.lighting
    ) {
      this.applySkinAndLighting(next.skinTone, next.finish, next.lighting);
      if (next.osteologyOverlay === prev.osteologyOverlay && next.osteologyOverlay !== 'off') {
        this.rig.setOsteologyOverlay(next.osteologyOverlay);
      }
    }

    if (next.osteologyOverlay !== prev.osteologyOverlay) {
      this.rig.setOsteologyOverlay(next.osteologyOverlay);
    }

    if (next.cameraPreset !== prev.cameraPreset) {
      this.transitionToCameraPreset(next.cameraPreset);
    }

    if (!next.followCursor) {
      this.pointerTarget.x = 0;
      this.pointerTarget.y = 0;
    }
  }

  public transitionToCameraPreset(presetId: CameraPresetId) {
    const preset = CAMERA_PRESETS[presetId];
    this.cameraTransition.goalPos.set(...preset.pos);
    this.cameraTransition.goalTarget.set(...preset.target);
    this.cameraTransition.active = true;
  }

  private applySkinAndLighting(
    toneId: SkinToneId,
    finish: FinishMode,
    moodId: LightingMoodId,
  ) {
    const mood = LIGHTING_MOODS[moodId];
    this.scene.background = new THREE.Color(mood.bg);
    this.scene.fog = new THREE.Fog(mood.fog, 48, 125);
    this.renderer.toneMappingExposure = mood.exposure;
    this.scene.environmentIntensity = mood.envInt;

    this.hemiLight.color.set(mood.hemiSky);
    this.hemiLight.groundColor.set(mood.hemiGround);
    this.hemiLight.intensity = mood.hemiInt;

    this.keyLight.color.set(mood.keyColor);
    this.keyLight.intensity = mood.keyInt;
    this.keyLight.position.set(...mood.keyPos);

    this.fillLight.color.set(mood.fillColor);
    this.fillLight.intensity = mood.fillInt;
    this.fillLight.position.set(...mood.fillPos);

    this.rimLight.color.set(mood.rimColor);
    this.rimLight.intensity = mood.rimInt;
    this.rimLight.position.set(...mood.rimPos);

    this.materials.plinthMaterial.color.set(mood.plinthColor);
    this.materials.collarMaterial.color.set(mood.collarColor);
    this.materials.shadowMaterial.opacity = mood.shadowOpacity;

    this.materials.applySkinPreset(toneId, finish);
    this.baseSssStrength = this.materials.uniforms.uSssStrength.value;
    this.materials.uniforms.uSssStrength.value = this.baseSssStrength * mood.sssBoost;
    this.materials.uniforms.uLightDir.value.set(...mood.keyPos).normalize();
    this.materials.uniforms.uRimDir.value.set(...mood.rimPos).normalize();
    this.materials.uniforms.uRimColor.value.set(mood.rimColor);
  }

  /**
   * Software-WebGL-safe frame pacer: waits for CPU WebGL draw completion
   * via fenceSync before pausing briefly so the main thread stays responsive.
   */
  private afterDraw(cb: () => void) {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (gl && typeof gl.fenceSync === 'function') {
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (this.isDisposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          this.frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          this.frameId = window.setTimeout(cb, 80);
        }
      };
      this.frameId = window.setTimeout(poll, 5);
    } else {
      this.frameId = window.setTimeout(cb, 90);
    }
  }

  private tick = () => {
    if (this.isDisposed) return;

    const now = performance.now();
    const dt = Math.min(0.08, Math.max(0.001, (now - this.lastTickTime) / 1000));
    this.lastTickTime = now;
    const elapsedSec = (now - this.clockStart) / 1000;

    // 1. Living cardiac pulse ("lub-dub")
    const pulse = sampleCardiacPulse(elapsedSec, this.state.bpm);
    this.materials.uniforms.uTime.value = elapsedSec;
    this.materials.uniforms.uPulse.value = pulse;
    if (this.pulseCallback && Math.floor(elapsedSec * 8) !== Math.floor((elapsedSec - dt) * 8)) {
      this.pulseCallback(pulse);
    }

    // 2. Smooth pointer gaze inclination
    this.pointerSmooth.x = damp(this.pointerSmooth.x, this.pointerTarget.x, 3.8, dt);
    this.pointerSmooth.y = damp(this.pointerSmooth.y, this.pointerTarget.y, 3.8, dt);

    // 3. Evaluate dynamic living bone pose & damp smoothly
    const targetPose = evaluateTargetPose(
      this.state.gesture,
      elapsedSec,
      pulse,
      this.pointerSmooth.x,
      this.pointerSmooth.y,
      this.state.fingerOverrides,
    );

    const lambda = this.isSoftwareGl ? 10.0 : 6.8;
    for (const def of BONE_DEFS) {
      const cur = this.currentJointAngles[def.id];
      const tgt = targetPose[def.id];
      cur.x = damp(cur.x, tgt.x, lambda, dt);
      cur.y = damp(cur.y, tgt.y, lambda, dt);
      cur.z = damp(cur.z, tgt.z, lambda, dt);
      this.applyBonePose(def.id, cur.x, cur.y, cur.z);
    }

    // 3b. Run unified Vol II Ch 3 & Ch 4 deformation pipeline (PSD + Hybrid DQS/LBS + Contact + Normals)
    this.rig.applyPoseDeformation(this.currentJointAngles, dt);

    // 4. Evaluate biomechanical activation drivers filtered through 2-time-constant Prony memory
    const rawDrv = evaluateRawDrivers(this.currentJointAngles);
    this.materials.uniforms.uThenarAct.value = stepPronyState(this.pronyDrivers.thenar, rawDrv.thenarAct, dt);
    this.materials.uniforms.uFdiAct.value = stepPronyState(this.pronyDrivers.fdi, rawDrv.fdiAct, dt);
    this.materials.uniforms.uEplAct.value = stepPronyState(this.pronyDrivers.epl, rawDrv.eplAct, dt);
    this.materials.uniforms.uEipAct.value = stepPronyState(this.pronyDrivers.eip, rawDrv.eipPointAct, dt);
    this.materials.uniforms.uGripAct.value = stepPronyState(this.pronyDrivers.grip, rawDrv.gripAct, dt);
    this.materials.uniforms.uPleatFactor.value = stepPronyState(this.pronyDrivers.pleat, rawDrv.dorsalPleatFactor, dt);
    this.materials.uniforms.uNatatoryTension.value = stepPronyState(this.pronyDrivers.natatory, rawDrv.natatoryTension, dt);

    // Map user venous slider (0..1 -> -5..55 cm vertical drop relative to heart) via Shykoff curve
    const dropCm = -4 + this.state.venousEngorgement * 58;
    const transmuralMmHg = Math.max(0, computeHydrostaticMmHg(dropCm));
    const shykoff = computeShykoffDistention(transmuralMmHg, this.state.handTemperature);
    this.materials.uniforms.uEngorgement.value = shykoff;
    this.materials.uniforms.uTemperature.value = this.state.handTemperature;

    // Keep skinned forearm seated firmly inside the bronze wrist collar (zero gap!)
    this.rig.skinnedMesh.position.y = 0;

    // 5. Smooth spherical arc camera preset glide (orbits around target, never slices through hand!)
    if (this.cameraTransition.active) {
      const alpha = 1 - Math.exp(-(this.isSoftwareGl ? 9.5 : 5.6) * dt);
      this.controls.target.lerp(this.cameraTransition.goalTarget, alpha);

      const curOff = this.camera.position.clone().sub(this.controls.target);
      const goalOff = this.cameraTransition.goalPos.clone().sub(this.cameraTransition.goalTarget);
      const curSph = new THREE.Spherical().setFromVector3(curOff);
      const goalSph = new THREE.Spherical().setFromVector3(goalOff);

      // Shortest angular arc for azimuth theta
      let dTheta = goalSph.theta - curSph.theta;
      while (dTheta > Math.PI) dTheta -= Math.PI * 2;
      while (dTheta < -Math.PI) dTheta += Math.PI * 2;

      curSph.radius += (goalSph.radius - curSph.radius) * alpha;
      curSph.phi += (goalSph.phi - curSph.phi) * alpha;
      curSph.theta += dTheta * alpha;

      this.camera.position.copy(this.controls.target).add(new THREE.Vector3().setFromSpherical(curSph));

      if (
        this.camera.position.distanceTo(this.cameraTransition.goalPos) < 0.08 &&
        this.controls.target.distanceTo(this.cameraTransition.goalTarget) < 0.08
      ) {
        this.camera.position.copy(this.cameraTransition.goalPos);
        this.controls.target.copy(this.cameraTransition.goalTarget);
        this.cameraTransition.active = false;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    if (this.isSoftwareGl) {
      this.afterDraw(this.tick);
    } else {
      this.frameId = requestAnimationFrame(this.tick);
    }
  };

  public dispose() {
    this.isDisposed = true;
    cancelAnimationFrame(this.frameId);
    window.clearTimeout(this.frameId);

    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('pointermove', this.handlePointerMove);
    this.renderer.domElement.removeEventListener('webglcontextlost', this.handleContextLost);
    this.renderer.domElement.removeEventListener('webglcontextrestored', this.handleContextRestored);

    this.controls.removeEventListener('start', this.handleControlStart);
    this.controls.dispose();

    this.rig.dispose();
    this.materials.dispose();
    this.textures.dispose();
    if (this.scene.environment) {
      this.scene.environment.dispose();
      this.scene.environment = null;
    }
    this.renderer.dispose();

    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
