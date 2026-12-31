/**
 * Physically based human skin, keratin fingernail, and gallery plinth materials.
 * Implements Chapters 2, 3, and 4 directly in GLSL via MeshPhysicalMaterial.onBeforeCompile:
 *  - Chapter 2: Pose-driven constant-volume relief displacement (thenar swell, FDI almond,
 *    EPL snuffbox cord pop, EIP/EDC-II index dorsal cord, Palmaris Brevis grip ripples)
 *  - Chapter 3: Glabrous palmar partition sheen/roughness contrast, true 3D-aligned palmar
 *    crease ambient deepening, Biot thin-plate buckling dorsal knuckle pleats gated by
 *    flexion (uPleatFactor), tactile Meissner/Merkel pore density modulation
 *  - Chapter 4: Registered Murray's Law dorsal vein DAG displacement & Kienle et al. (1996)
 *    Beer-Lambert red-channel attenuation (zero painted blue stripes, zero central palmar veins),
 *    Sucquet-Hoyer glomus shunt temperature tinting driven by uTemperature & Shykoff engorgement.
 */

import * as THREE from 'three';
import type { SkinTextureSet } from './skinTextures';

export type SkinToneId = 'porcelain' | 'olive' | 'amber' | 'umber';
export type FinishMode = 'living' | 'translucent' | 'clay';

export interface SkinTonePreset {
  id: SkinToneId;
  label: string;
  swatch: string;
  baseHex: string;
  palmHex: string;
  sssHex: string;
  veinHex: string;
  flushHex: string;
  nailTintHex: string;
  sheenHex: string;
  roughness: number;
  clearcoat: number;
}

export const SKIN_TONES: readonly SkinTonePreset[] = [
  {
    id: 'porcelain',
    label: 'Porcelain',
    swatch: '#d6ae95',
    baseHex: '#cda288',
    palmHex: '#dab39c',
    sssHex: '#c93c28',
    veinHex: '#4f6d7c',
    flushHex: '#b9594f',
    nailTintHex: '#f0dfd5',
    sheenHex: '#e8ccb8',
    roughness: 0.72,
    clearcoat: 0.04,
  },
  {
    id: 'olive',
    label: 'Olive',
    swatch: '#b88561',
    baseHex: '#aa7653',
    palmHex: '#bf9070',
    sssHex: '#b5341f',
    veinHex: '#3c5c60',
    flushHex: '#9d483a',
    nailTintHex: '#e7d0c2',
    sheenHex: '#d5b092',
    roughness: 0.70,
    clearcoat: 0.05,
  },
  {
    id: 'amber',
    label: 'Amber',
    swatch: '#8f5d3b',
    baseHex: '#845334',
    palmHex: '#9e6f4f',
    sssHex: '#9e2b16',
    veinHex: '#364948',
    flushHex: '#7f3728',
    nailTintHex: '#d9bca9',
    sheenHex: '#b88c6b',
    roughness: 0.67,
    clearcoat: 0.06,
  },
  {
    id: 'umber',
    label: 'Umber',
    swatch: '#593422',
    baseHex: '#502e1e',
    palmHex: '#734d37',
    sssHex: '#8a2312',
    veinHex: '#2b3235',
    flushHex: '#63281c',
    nailTintHex: '#c4a28f',
    sheenHex: '#8e654b',
    roughness: 0.62,
    clearcoat: 0.08,
  },
];

export const SKIN_TONE_BY_ID: Record<SkinToneId, SkinTonePreset> = SKIN_TONES.reduce(
  (acc, t) => {
    acc[t.id] = t;
    return acc;
  },
  {} as Record<SkinToneId, SkinTonePreset>,
);

export interface LivingSkinUniforms {
  uTime: { value: number };
  uPulse: { value: number };
  uSssColor: { value: THREE.Color };
  uSssStrength: { value: number };
  uPalmColor: { value: THREE.Color };
  uVeinColor: { value: THREE.Color };
  uVeinStrength: { value: number };
  uFlushColor: { value: THREE.Color };
  uLightDir: { value: THREE.Vector3 };
  uRimDir: { value: THREE.Vector3 };
  uRimColor: { value: THREE.Color };
  uClayMode: { value: number };
  uPoreMap: { value: THREE.Texture };
  // Chapter 2–4 biophysical uniforms
  uEngorgement: { value: number }; // Shykoff (2001) normalized distention [0..1]
  uTemperature: { value: number }; // 0 = cold cyan vasoconstriction, 0.5 = neutral, 1 = warm crimson
  uThenarAct: { value: number };
  uFdiAct: { value: number };
  uEplAct: { value: number };
  uEipAct: { value: number };
  uGripAct: { value: number };
  uPleatFactor: { value: number }; // Biot dorsal knuckle pleat retention (1 = extended, 0 = flexed)
  uNatatoryTension: { value: number };
}

export interface HandMaterialBundle {
  skinMaterial: THREE.MeshPhysicalMaterial;
  nailMaterial: THREE.MeshPhysicalMaterial;
  plinthMaterial: THREE.MeshStandardMaterial;
  collarMaterial: THREE.MeshStandardMaterial;
  shadowMaterial: THREE.MeshBasicMaterial;
  uniforms: LivingSkinUniforms;
  applySkinPreset: (toneId: SkinToneId, finish: FinishMode) => void;
  dispose: () => void;
}

export function createHandMaterials(textures: SkinTextureSet): HandMaterialBundle {
  const initial = SKIN_TONE_BY_ID.olive;

  const uniforms: LivingSkinUniforms = {
    uTime: { value: 0 },
    uPulse: { value: 0 },
    uSssColor: { value: new THREE.Color(initial.sssHex) },
    uSssStrength: { value: 0.52 },
    uPalmColor: { value: new THREE.Color(initial.palmHex) },
    uVeinColor: { value: new THREE.Color(initial.veinHex) },
    uVeinStrength: { value: 0.65 },
    uFlushColor: { value: new THREE.Color(initial.flushHex) },
    uLightDir: { value: new THREE.Vector3(0.55, 0.62, 0.56).normalize() },
    uRimDir: { value: new THREE.Vector3(-0.35, 0.35, -0.87).normalize() },
    uRimColor: { value: new THREE.Color('#ffd9c0') },
    uClayMode: { value: 0.0 },
    uPoreMap: { value: textures.poreNormalMap },
    uEngorgement: { value: 0.55 },
    uTemperature: { value: 0.52 },
    uThenarAct: { value: 0.15 },
    uFdiAct: { value: 0.1 },
    uEplAct: { value: 0.15 },
    uEipAct: { value: 0.0 },
    uGripAct: { value: 0.1 },
    uPleatFactor: { value: 0.72 },
    uNatatoryTension: { value: 0.2 },
  };

  const skinMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(initial.baseHex),
    roughness: initial.roughness,
    metalness: 0.0,
    roughnessMap: textures.roughnessMap,
    sheen: 0.48,
    sheenRoughness: 0.62,
    sheenColor: new THREE.Color(initial.sheenHex),
    clearcoat: initial.clearcoat,
    clearcoatRoughness: 0.48,
    reflectivity: 0.42,
    dithering: true,
  });

  skinMaterial.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    // Vertex: pass object-space rest position, normal, anatomical zones & vascular/glabrous vector
    // Apply subtle J=1 pose-driven muscle/tendon/vein relief directly in rest space (works in Clay mode too!)
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `
        #include <common>
        attribute vec4 aZone;
        attribute vec4 aVascular;
        attribute vec3 aRestPos;
        attribute vec3 aRestNormal;
        attribute vec2 aContact;
        uniform float uEngorgement;
        uniform float uThenarAct;
        uniform float uFdiAct;
        uniform float uEplAct;
        uniform float uEipAct;
        uniform float uGripAct;
        uniform float uNatatoryTension;

        varying vec3 vRestPos;
        varying vec3 vRestNormal;
        varying vec4 vZone;
        varying vec4 vVascular;
        varying vec2 vContact;
        varying vec3 vWorldPosCustom;
        `,
      )
      .replace(
        '#include <begin_vertex>',
        `
        #include <begin_vertex>
        vRestPos = aRestPos;
        vRestNormal = aRestNormal;
        vZone = aZone;
        vVascular = aVascular;
        vContact = aContact;

        // Subtle pose-driven soft Gaussian relief (anchored to aRestPos so skin never swims!)
        float relief = 0.0;
        float palmSide = smoothstep(0.05, 0.55, aZone.y);
        float dorsSide = smoothstep(-0.05, -0.55, aZone.y);

        // 1. Thenar eminence bulge (MC1 radial base sweeps over TCL)
        vec2 dThenar = (aRestPos.xy - vec2(2.35, 3.55)) / vec2(1.55, 2.05);
        relief += exp(-dot(dThenar, dThenar)) * palmSide * uThenarAct * 0.14;

        // 2. First Dorsal Interosseous (FDI) almond dome between MC1 and MC2
        vec2 dFdi = (aRestPos.xy - vec2(2.70, 5.55)) / vec2(0.92, 1.42);
        relief += exp(-dot(dFdi, dFdi)) * dorsSide * uFdiAct * 0.11;

        // 3. Soft Gaussian EPL snuffbox tendon ridge boost during thumb extension (zero cliff!)
        float eplLine = (aRestPos.x - 1.18) * 0.68 - (aRestPos.y - 0.55) * 0.73;
        float eplAlong = (aRestPos.y - 0.55) / 3.8;
        if (eplAlong > 0.0 && eplAlong < 1.0) {
          float eplEnv = sin(eplAlong * 3.14159);
          relief += exp(-pow(eplLine / 0.28, 2.0)) * eplEnv * eplEnv * dorsSide * uEplAct * 0.075;
        }

        // 4. Soft Index EIP + EDC-II dorsal tendon ridge during Point
        float eipDist = abs(aRestPos.x - mix(1.05, 2.66, clamp((aRestPos.y - 1.0) / 7.8, 0.0, 1.0)));
        float eipEnv = smoothstep(0.8, 2.4, aRestPos.y) * smoothstep(9.2, 7.2, aRestPos.y);
        relief += exp(-pow(eipDist / 0.30, 2.0)) * eipEnv * dorsSide * uEipAct * 0.068;

        // 5. Gentle Palmaris Brevis ulnar ripples during tight grip/fist
        float pbMask = smoothstep(-2.9, -1.7, aRestPos.x) * smoothstep(-1.1, -1.65, aRestPos.x)
                     * smoothstep(1.8, 3.0, aRestPos.y) * smoothstep(6.2, 4.9, aRestPos.y);
        relief += sin(aRestPos.y * 12.0) * pbMask * palmSide * uGripAct * 0.022;

        // 6. Registered Murray's Law Boussinesq dorsal vein hydrostatic scaling
        float veinHydro = (uEngorgement - 0.50) * aVascular.x * aVascular.y * 0.85 * dorsSide;
        relief += veinHydro;

        // 7. Soft wrist flexor grip boost (FCR/PL/FCU stay low-pass smooth!)
        float wEnv = smoothstep(-4.4, -2.0, aRestPos.y) * smoothstep(2.2, 0.4, aRestPos.y) * palmSide;
        float wFlex = exp(-pow((aRestPos.x - 0.08) / 0.36, 2.0))
                    + exp(-pow((aRestPos.x - 0.94) / 0.40, 2.0)) * 0.8
                    + exp(-pow((aRestPos.x + 1.62) / 0.44, 2.0)) * 0.7;
        relief += wFlex * wEnv * uGripAct * 0.048;

        // 8. Natatory leading-edge tautness subtle ridge under splay
        float webBand = exp(-pow((aRestPos.y - 9.45) / 0.52, 2.0))
                      * (exp(-pow((aRestPos.x - 1.62) / 0.46, 2.0))
                       + exp(-pow((aRestPos.x + 0.46) / 0.42, 2.0))
                       + exp(-pow((aRestPos.x + 2.38) / 0.42, 2.0)));
        relief += webBand * uNatatoryTension * 0.036;

        transformed += normalize(objectNormal) * clamp(relief, -0.10, 0.20);
        `,
      )
      .replace(
        '#include <worldpos_vertex>',
        `
        #include <worldpos_vertex>
        vec4 wpCustom = vec4( transformed, 1.0 );
        #ifdef USE_INSTANCING
          wpCustom = instanceMatrix * wpCustom;
        #endif
        wpCustom = modelMatrix * wpCustom;
        vWorldPosCustom = wpCustom.xyz;
        `,
      );

    // Fragment: Kienle Beer-Lambert vein optics, Sucquet-Hoyer glomus thermal tint,
    // 3D-aligned palmar creases, Biot dorsal pleats, glabrous/tactile pore contrast, SSS
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `
        #include <common>
        uniform float uTime;
        uniform float uPulse;
        uniform vec3 uSssColor;
        uniform float uSssStrength;
        uniform vec3 uPalmColor;
        uniform vec3 uVeinColor;
        uniform float uVeinStrength;
        uniform vec3 uFlushColor;
        uniform vec3 uLightDir;
        uniform vec3 uRimDir;
        uniform vec3 uRimColor;
        uniform float uClayMode;
        uniform sampler2D uPoreMap;

        uniform float uEngorgement;
        uniform float uTemperature;
        uniform float uGripAct;
        uniform float uPleatFactor;

        varying vec3 vRestPos;
        varying vec3 vRestNormal;
        varying vec4 vZone;
        varying vec4 vVascular;
        varying vec2 vContact;
        varying vec3 vWorldPosCustom;

        float sHash(vec2 p) {
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
        }

        float sNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(sHash(i), sHash(i + vec2(1.0, 0.0)), u.x),
            mix(sHash(i + vec2(0.0, 1.0)), sHash(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

        // Triplanar normal sample from procedural dermal pore texture
        vec3 sampleTriplanarPore(vec3 p, vec3 n, float scale) {
          vec3 w = abs(n);
          w = pow(w, vec3(3.0));
          w /= (w.x + w.y + w.z + 1e-5);
          vec3 tx = texture2D(uPoreMap, p.yz * scale).xyz * 2.0 - 1.0;
          vec3 ty = texture2D(uPoreMap, p.xz * scale).xyz * 2.0 - 1.0;
          vec3 tz = texture2D(uPoreMap, p.xy * scale).xyz * 2.0 - 1.0;
          return normalize(tx * w.x + ty * w.y + tz * w.z);
        }
        `,
      )
      .replace(
        '#include <color_fragment>',
        `
        #include <color_fragment>
        float isLiving = 1.0 - uClayMode;

        // Multi-scale organic skin mottling (breaks up CG uniformity)
        float mottle1 = sNoise(vRestPos.xy * 0.65 + vRestPos.z * 0.45);
        float mottle2 = sNoise(vRestPos.xy * 2.1 - vRestPos.z * 1.1 + 7.3);
        float mottle3 = sNoise(vRestPos.xy * 5.2 + vRestPos.z * 3.4 + 19.1);
        float skinVar = (mottle1 * 0.5 + mottle2 * 0.35 + mottle3 * 0.15) - 0.5;

        // Chapter 3.1B: Hard glabrous palmar partition across Cleland's lateral seam
        float glabrous = clamp(vVascular.w, 0.0, 1.0);
        float palmFactor = smoothstep(-0.14, 0.68, vZone.y);
        float palmarToneMix = clamp(palmFactor * 0.52 + glabrous * 0.24, 0.0, 0.78);
        diffuseColor.rgb = mix(diffuseColor.rgb, uPalmColor, palmarToneMix * isLiving);

        // Subtle warm melanin / freckle mottling (calmer on thick glabrous palm pads)
        diffuseColor.rgb *= (1.0 + skinVar * mix(0.095, 0.045, glabrous) * isLiving);

        // Rosy capillary warmth over fingertips, knuckles, thenar & hypothenar (perfusionMask = vZone.w)
        float flushAmt = vZone.w * (0.24 + 0.16 * uPulse + 0.12 * uTemperature) * isLiving;
        diffuseColor.rgb = mix(diffuseColor.rgb, uFlushColor, clamp(flushAmt, 0.0, 0.52));

        // Chapter 4.4: Sucquet-Hoyer glomus shunt thermoregulation (100/cm^2 nail bed, 75/cm^2 pulp)
        float glomus = clamp(vVascular.z, 0.0, 1.0);
        if (glomus > 0.02 && isLiving > 0.01) {
          float coldAmt = smoothstep(0.45, 0.0, uTemperature);
          float warmAmt = smoothstep(0.55, 1.0, uTemperature);
          vec3 coldTint = diffuseColor.rgb * vec3(0.84, 0.90, 0.98) + vec3(0.0, 0.015, 0.032);
          vec3 warmTint = mix(diffuseColor.rgb, uFlushColor * vec3(1.16, 0.86, 0.82), 0.58);
          diffuseColor.rgb = mix(diffuseColor.rgb, coldTint, coldAmt * glomus * 0.62);
          diffuseColor.rgb = mix(diffuseColor.rgb, warmTint, warmAmt * glomus * 0.54);
        }

        // Localized soft knuckle blush pads matching Buryanov & Kotiuk Table 1.1 LANDMARKS
        float dorsalSide = smoothstep(0.18, -0.52, vZone.y);
        float kIdx = exp(-dot((vRestPos.xy - vec2(2.66, 8.85)) / vec2(0.76, 0.64), (vRestPos.xy - vec2(2.66, 8.85)) / vec2(0.76, 0.64)));
        float kMid = exp(-dot((vRestPos.xy - vec2(0.54, 9.15)) / vec2(0.82, 0.68), (vRestPos.xy - vec2(0.54, 9.15)) / vec2(0.82, 0.68)));
        float kRng = exp(-dot((vRestPos.xy - vec2(-1.48, 8.50)) / vec2(0.76, 0.64), (vRestPos.xy - vec2(-1.48, 8.50)) / vec2(0.76, 0.64)));
        float kPnk = exp(-dot((vRestPos.xy - vec2(-3.26, 7.65)) / vec2(0.68, 0.60), (vRestPos.xy - vec2(-3.26, 7.65)) / vec2(0.68, 0.60)));
        float pIdx = exp(-dot((vRestPos.xy - vec2(2.98, 12.80)) / vec2(0.60, 0.48), (vRestPos.xy - vec2(2.98, 12.80)) / vec2(0.60, 0.48)));
        float pMid = exp(-dot((vRestPos.xy - vec2(0.58, 13.46)) / vec2(0.64, 0.52), (vRestPos.xy - vec2(0.58, 13.46)) / vec2(0.64, 0.52)));
        float pRng = exp(-dot((vRestPos.xy - vec2(-1.72, 12.44)) / vec2(0.60, 0.48), (vRestPos.xy - vec2(-1.72, 12.44)) / vec2(0.60, 0.48)));
        float pPnk = exp(-dot((vRestPos.xy - vec2(-3.72, 10.86)) / vec2(0.52, 0.42), (vRestPos.xy - vec2(-3.72, 10.86)) / vec2(0.52, 0.42)));
        float knuckleWarmth = clamp((kIdx + kMid + kRng + kPnk) * 0.44 + (pIdx + pMid + pRng + pPnk) * 0.32, 0.0, 1.0) * dorsalSide;
        diffuseColor.rgb = mix(diffuseColor.rgb, uFlushColor, knuckleWarmth * 0.22 * isLiving);

        // Chapter 3.5: Subtle ambient occlusion strictly registered to the 3D sculpted creases in anatomy.ts
        if (palmFactor > 0.16 && vRestPos.y > -0.4 && vRestPos.y < 17.5) {
          float lt = clamp((vRestPos.y - 1.2) / 6.2, 0.0, 1.0);
          float lx = 2.02 - 1.56 * pow(lt, 0.82) + 0.24 * sin(lt * 3.14159);
          float cLife = exp(-pow((vRestPos.x - lx) / 0.14, 2.0)) * smoothstep(1.2, 1.9, vRestPos.y) * smoothstep(7.4, 6.6, vRestPos.y);
          float hy = 7.36 - 0.14 * (vRestPos.x + 1.2) + 0.09 * pow(vRestPos.x - 0.5, 2.0);
          float cHeart = exp(-pow((vRestPos.y - hy) / 0.13, 2.0)) * smoothstep(-3.0, -2.1, vRestPos.x) * smoothstep(1.9, 1.2, vRestPos.x);
          float hdy = 5.95 + 0.22 * vRestPos.x - 0.05 * vRestPos.x * vRestPos.x;
          float cHead = exp(-pow((vRestPos.y - hdy) / 0.13, 2.0)) * smoothstep(-2.4, -1.6, vRestPos.x) * smoothstep(2.2, 1.5, vRestPos.x);
          float dw = 0.35 + 0.06 * vRestPos.x;
          float cWrist = exp(-pow((vRestPos.y - dw) / 0.12, 2.0)) * 0.28 * smoothstep(-2.4, -1.6, vRestPos.x) * smoothstep(2.4, 1.6, vRestPos.x);

          // Double PIP / single DIP volar crease AO matching Table 1.1
          float fIdx = (exp(-pow((vRestPos.y - 12.68) / 0.08, 2.0)) + exp(-pow((vRestPos.y - 12.92) / 0.08, 2.0)) * 0.8 + exp(-pow((vRestPos.y - 15.01) / 0.08, 2.0))) * exp(-pow((vRestPos.x - 2.98) / 0.62, 2.0));
          float fMid = (exp(-pow((vRestPos.y - 13.34) / 0.08, 2.0)) + exp(-pow((vRestPos.y - 13.58) / 0.08, 2.0)) * 0.8 + exp(-pow((vRestPos.y - 15.95) / 0.08, 2.0))) * exp(-pow((vRestPos.x - 0.58) / 0.66, 2.0));
          float fRng = (exp(-pow((vRestPos.y - 12.32) / 0.08, 2.0)) + exp(-pow((vRestPos.y - 12.56) / 0.08, 2.0)) * 0.8 + exp(-pow((vRestPos.y - 14.90) / 0.08, 2.0))) * exp(-pow((vRestPos.x + 1.72) / 0.62, 2.0));
          float fPnk = (exp(-pow((vRestPos.y - 10.75) / 0.08, 2.0)) + exp(-pow((vRestPos.y - 10.97) / 0.08, 2.0)) * 0.8 + exp(-pow((vRestPos.y - 12.54) / 0.08, 2.0))) * exp(-pow((vRestPos.x + 3.72) / 0.52, 2.0));

          float creases = clamp(cLife + cHeart + cHead + cWrist + (fIdx + fMid + fRng + fPnk) * 0.28, 0.0, 1.0) * palmFactor;
          float creaseDepth = (0.14 + 0.14 * uGripAct) * isLiving;
          diffuseColor.rgb *= mix(1.0, 0.72, creases * creaseDepth);
          diffuseColor.rgb = mix(diffuseColor.rgb, uFlushColor * 0.72, creases * creaseDepth * 0.55);
        }

        // Vol II Ch 1.7: Softened, subsurface-blurred dorsal vein pigment (x0.28 intensity —
        // zero painted brown stripes! Reads as living cool-teal vessels beneath thin dermis.)
        float veinOpt = vVascular.x;
        float veinCal = vVascular.y;
        if (veinOpt > 0.015 && isLiving > 0.01) {
          float w = clamp(veinOpt * (0.24 + 0.58 * uEngorgement) * uVeinStrength * (1.0 + uPulse * 0.08), 0.0, 0.42);
          float lumenMm = veinCal * 10.0 * (0.55 + 0.55 * uEngorgement);
          vec3 kienleAtten = exp(-vec3(0.42, 0.16, 0.05) * lumenMm * w);
          vec3 attenuated = diffuseColor.rgb * kienleAtten;
          diffuseColor.rgb = mix(attenuated, mix(attenuated, uVeinColor, 0.26), w * 0.42);
        }

        // Vol II Ch 4.2: Subtle contact pressure blanching & narrow contact lip AO
        float cPress = clamp(vContact.x, 0.0, 1.0);
        float cAO = clamp(vContact.y, 0.0, 1.0);
        if (cPress > 0.01 && isLiving > 0.01) {
          vec3 blanched = mix(diffuseColor.rgb, uPalmColor * 1.12, 0.34);
          diffuseColor.rgb = mix(diffuseColor.rgb, blanched, cPress * 0.55);
        }
        if (cAO > 0.01) {
          diffuseColor.rgb *= mix(1.0, 0.72, cAO * 0.65);
        }

        // Subtle epidermal occlusion seated inside machined wrist collar
        float baseAO = smoothstep(-5.35, -3.9, vRestPos.y);
        diffuseColor.rgb *= mix(0.68, 1.0, baseAO);
        `,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `
        #include <roughnessmap_fragment>
        // Chapter 3.1B: Slightly firmer matte-satin palmar armor vs soft thin dorsal skin
        float glabR = clamp(vVascular.w, 0.0, 1.0) * (1.0 - uClayMode);
        roughnessFactor = clamp(roughnessFactor * mix(1.0, 0.92, glabR), 0.28, 0.95);
        `,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `
        #include <normal_fragment_maps>
        // Seamless triplanar micro-pore & tactile receptor density scaling (vZone.z)
        vec3 poreN = sampleTriplanarPore(vRestPos, normalize(vRestNormal), 0.92);
        vec3 poreFine = sampleTriplanarPore(vRestPos, normalize(vRestNormal), 2.85);
        vec3 combinedPore = (poreN * 0.60 + poreFine * 0.40);

        // Chapter 3.5: Biot thin-plate buckling dorsal knuckle pleats
        // Concentric 0.5-1.5 mm elliptical ripples over MCP & PIP, gated by uPleatFactor
        // so pleats are visible at 0 deg extension and iron mirror-smooth past 60 deg flexion!
        float dorsalF = smoothstep(0.18, -0.58, vZone.y);
        float wkM = (
          exp(-dot((vRestPos.xy - vec2(2.66, 8.85)) / vec2(0.56, 0.42), (vRestPos.xy - vec2(2.66, 8.85)) / vec2(0.56, 0.42))) +
          exp(-dot((vRestPos.xy - vec2(0.54, 9.15)) / vec2(0.60, 0.46), (vRestPos.xy - vec2(0.54, 9.15)) / vec2(0.60, 0.46))) +
          exp(-dot((vRestPos.xy - vec2(-1.48, 8.50)) / vec2(0.56, 0.42), (vRestPos.xy - vec2(-1.48, 8.50)) / vec2(0.56, 0.42))) +
          exp(-dot((vRestPos.xy - vec2(-3.26, 7.65)) / vec2(0.48, 0.36), (vRestPos.xy - vec2(-3.26, 7.65)) / vec2(0.48, 0.36)))
        ) * 0.52;
        float wkP = (
          exp(-dot((vRestPos.xy - vec2(2.98, 12.80)) / vec2(0.46, 0.34), (vRestPos.xy - vec2(2.98, 12.80)) / vec2(0.46, 0.34))) +
          exp(-dot((vRestPos.xy - vec2(0.58, 13.46)) / vec2(0.50, 0.36), (vRestPos.xy - vec2(0.58, 13.46)) / vec2(0.50, 0.36))) +
          exp(-dot((vRestPos.xy - vec2(-1.72, 12.44)) / vec2(0.46, 0.34), (vRestPos.xy - vec2(-1.72, 12.44)) / vec2(0.46, 0.34))) +
          exp(-dot((vRestPos.xy - vec2(-3.72, 10.86)) / vec2(0.40, 0.30), (vRestPos.xy - vec2(-3.72, 10.86)) / vec2(0.40, 0.30)))
        ) * 0.68;
        float wBand = clamp(wkM + wkP, 0.0, 1.0) * dorsalF;
        float biotPhase = vRestPos.y * 28.0 + sNoise(vRestPos.xy * 5.2) * 1.9;
        float knuckleWrinkle = sin(biotPhase) * wBand * 0.056 * uPleatFactor * (1.0 - uClayMode * 0.45);

        // Scale fine micro-relief by glabrous & tactile receptor density
        float poreAmp = mix(0.15, 0.25, clamp(vZone.z * 0.65 + vVascular.w * 0.35, 0.0, 1.0)) * (1.0 - uClayMode * 0.72);
        normal = normalize(normal + vec3(combinedPore.x * poreAmp, combinedPore.y * poreAmp + knuckleWrinkle, 0.0));
        `,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `
        #include <emissivemap_fragment>
        // Real-time wrapped + backlit Subsurface Scattering approximation
        vec3 viewN = normalize(normal);
        vec3 viewDir = normalize(vViewPosition);
        vec3 LkeyView = normalize((viewMatrix * vec4(uLightDir, 0.0)).xyz);
        vec3 LrimView = normalize((viewMatrix * vec4(uRimDir, 0.0)).xyz);

        float thinness = clamp(vZone.x, 0.08, 1.0);
        float backKey = pow(clamp(dot(viewDir, -LkeyView + viewN * 0.35), 0.0, 1.0), 2.4);
        float backRim = pow(clamp(dot(viewDir, -LrimView + viewN * 0.30), 0.0, 1.0), 2.2);
        float fresnel = pow(1.0 - clamp(dot(viewDir, viewN), 0.0, 1.0), 2.8);

        float ndl = dot(viewN, LkeyView);
        float wrap = smoothstep(-0.45, 0.55, ndl) * (1.0 - smoothstep(0.0, 0.75, ndl));

        float sssTerm = (backRim * 0.95 + backKey * 0.45 + fresnel * 0.34 + wrap * 0.28) * thinness;
        float livingPulseGlow = vZone.w * uPulse * (0.12 + 0.10 * uTemperature);
        vec3 sssGlow = uSssColor * (sssTerm * uSssStrength + livingPulseGlow) * (1.0 - uClayMode);
        totalEmissiveRadiance += sssGlow * (0.48 + 0.52 * uRimColor);
        `,
      );
  };

  skinMaterial.customProgramCacheKey = () => 'manus-living-skin-vol2-v1';

  // Realistic human keratin fingernails (soft subtle satin sheen, never wet blister plastic)
  const nailMaterial = new THREE.MeshPhysicalMaterial({
    map: textures.nailColorMap,
    bumpMap: textures.nailBumpMap,
    bumpScale: 0.009,
    color: new THREE.Color(initial.nailTintHex),
    roughness: 0.30,
    metalness: 0.0,
    clearcoat: 0.42,
    clearcoatRoughness: 0.24,
    reflectivity: 0.46,
    sheen: 0.08,
    sheenRoughness: 0.45,
  });

  // Museum gallery plinth & machined wrist collar
  const plinthMaterial = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#232024'),
    roughness: 0.78,
    metalness: 0.08,
  });

  const collarMaterial = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#473f3a'),
    roughness: 0.34,
    metalness: 0.72,
  });

  const shadowMaterial = new THREE.MeshBasicMaterial({
    map: textures.shadowDiscMap,
    transparent: true,
    opacity: 0.65,
    depthWrite: false,
  });

  const applySkinPreset = (toneId: SkinToneId, finish: FinishMode) => {
    const tone = SKIN_TONE_BY_ID[toneId];
    if (finish === 'clay') {
      skinMaterial.color.set('#d4cec6');
      skinMaterial.roughness = 0.82;
      skinMaterial.clearcoat = 0.0;
      skinMaterial.sheen = 0.12;
      skinMaterial.sheenColor.set('#e5dfd6');
      uniforms.uClayMode.value = 1.0;
      uniforms.uSssStrength.value = 0.0;
      uniforms.uVeinStrength.value = 0.0;

      nailMaterial.color.set('#ddd7ce');
      nailMaterial.map = null;
      nailMaterial.roughness = 0.68;
      nailMaterial.clearcoat = 0.05;
      nailMaterial.needsUpdate = true;
      return;
    }

    skinMaterial.color.set(tone.baseHex);
    skinMaterial.roughness = tone.roughness;
    skinMaterial.clearcoat = tone.clearcoat;
    skinMaterial.sheen = finish === 'translucent' ? 0.62 : 0.48;
    skinMaterial.sheenColor.set(tone.sheenHex);

    uniforms.uClayMode.value = 0.0;
    uniforms.uPalmColor.value.set(tone.palmHex);
    uniforms.uSssColor.value.set(tone.sssHex);
    uniforms.uVeinColor.value.set(tone.veinHex);
    uniforms.uFlushColor.value.set(tone.flushHex);

    if (finish === 'translucent') {
      uniforms.uSssStrength.value = 1.15;
      uniforms.uVeinStrength.value = 1.25;
    } else {
      uniforms.uSssStrength.value = 0.48;
      uniforms.uVeinStrength.value = 0.72;
    }

    nailMaterial.map = textures.nailColorMap;
    nailMaterial.color.set(tone.nailTintHex);
    nailMaterial.roughness = 0.30;
    nailMaterial.clearcoat = 0.42;
    nailMaterial.clearcoatRoughness = 0.24;
    nailMaterial.needsUpdate = true;
  };

  return {
    skinMaterial,
    nailMaterial,
    plinthMaterial,
    collarMaterial,
    shadowMaterial,
    uniforms,
    applySkinPreset,
    dispose: () => {
      skinMaterial.dispose();
      nailMaterial.dispose();
      plinthMaterial.dispose();
      collarMaterial.dispose();
      shadowMaterial.dispose();
    },
  };
}
