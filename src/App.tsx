import { type CSSProperties, useEffect, useRef, useState } from "react";
import { Hands, type NormalizedLandmark, type Results } from "@mediapipe/hands";
import * as THREE from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";

const FINGERTIP_INDICES = [4, 8, 12, 16, 20];
const MAX_HANDS = 2;
const PARTICLES_PER_TIP = 120;
const PARTICLES_PER_HAND = FINGERTIP_INDICES.length * PARTICLES_PER_TIP;
const MAX_PARTICLES = MAX_HANDS * PARTICLES_PER_HAND;
const SCENE_DEPTH = 7;
const BEAM_LENGTH = 4.6;
const TIP_SMOOTHING = 0.38;
const MAX_PIXEL_RATIO = 1.6;
const TARGET_TRACKING_FPS = 30;
const STAR_COUNT = 900;
const GALAXY_STAR_COUNT = 4200;
const GALAXY_DUST_COUNT = 1800;
const TAU = Math.PI * 2;
const PRESETS = ["galaxy", "fireworks", "Saturn", "flower"] as const;
const SPACE_BLACK = 0x02030a;
const CinematicShader = {
  uniforms: {
    tDiffuse: { value: null },
    amount: { value: 0.0014 },
    grainAmount: { value: 0.028 },
    vignetteStrength: { value: 0.6 },
    time: { value: 0 },
  },
  vertexShader: `
    varying vec2 vUv;

    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    uniform sampler2D tDiffuse;
    uniform float amount;
    uniform float grainAmount;
    uniform float vignetteStrength;
    uniform float time;
    varying vec2 vUv;

    float random(vec2 co) {
      return fract(sin(dot(co.xy, vec2(12.9898, 78.233)) + time) * 43758.5453);
    }

    void main() {
      vec2 centered = vUv - 0.5;
      float edge = dot(centered, centered);
      vec2 offset = centered * amount * (1.0 + edge * 2.4);
      vec4 red = texture2D(tDiffuse, vUv + offset);
      vec4 green = texture2D(tDiffuse, vUv);
      vec4 blue = texture2D(tDiffuse, vUv - offset);
      vec3 color = vec3(red.r, green.g, blue.b);
      float vignette = smoothstep(0.86, 0.18, length(centered));
      color *= mix(1.0 - vignetteStrength, 1.02, vignette);
      color += (random(vUv * vec2(1280.0, 720.0)) - 0.5) * grainAmount;
      color = clamp(color, vec3(0.0), vec3(1.0));
      gl_FragColor = vec4(color, green.a);
    }
  `,
};

type Gesture = "none" | "openPalm" | "fist" | "indexOnly" | "pinch";
type ParticlePreset = (typeof PRESETS)[number];

type HandState = {
  tips: THREE.Vector3[];
  previousTips: THREE.Vector3[];
  speeds: number[];
  palmCenter: THREE.Vector3 | null;
  indexDirection: THREE.Vector3 | null;
  pinchPoint: THREE.Vector3 | null;
  gesture: Gesture;
  previousGesture: Gesture;
  burstFrames: number;
  movementSpeed: number;
  openness: number;
};

type Particle = {
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  target: THREE.Vector3;
  life: number;
  size: number;
  colorPhase: number;
  handIndex: number;
  fingertipIndex: number;
  orbit: number;
  modelPhase: number;
  modelRadius: number;
};

type TrackerStatus = "idle" | "loading" | "running" | "error";
type PostProcessingPipeline = {
  bloomPass: UnrealBloomPass;
  cinematicPass: ShaderPass;
  composer: EffectComposer;
};

function landmarkToScenePoint(landmark: NormalizedLandmark, width: number, height: number) {
  const aspect = width / height;
  return new THREE.Vector3(
    (landmark.x - 0.5) * SCENE_DEPTH * aspect,
    (0.5 - landmark.y) * SCENE_DEPTH,
    -landmark.z * 3,
  );
}

function randomInSphere(radius: number) {
  const vector = new THREE.Vector3(
    Math.random() - 0.5,
    Math.random() - 0.5,
    Math.random() - 0.5,
  );

  return vector.normalize().multiplyScalar(Math.random() * radius);
}

function createParticles() {
  return Array.from({ length: MAX_PARTICLES }, (_, index) => {
    const handIndex = Math.floor(index / PARTICLES_PER_HAND);
    const localIndex = index % PARTICLES_PER_HAND;
    const fingertipIndex = Math.floor(localIndex / PARTICLES_PER_TIP);

    return {
      position: randomInSphere(0.4),
      velocity: randomInSphere(0.02),
      target: new THREE.Vector3(),
      life: Math.random(),
      size: 0.08 + Math.random() * 0.16,
      colorPhase: Math.random(),
      handIndex,
      fingertipIndex,
      orbit: Math.random() * Math.PI * 2,
      modelPhase: Math.random(),
      modelRadius: 0.35 + Math.random() * 1.35,
    };
  });
}

function createHandStates() {
  return Array.from({ length: MAX_HANDS }, () => createHandState());
}

function createHandState(): HandState {
  return {
    tips: [],
    previousTips: [],
    speeds: [],
    palmCenter: null,
    indexDirection: null,
    pinchPoint: null,
    gesture: "none",
    previousGesture: "none",
    burstFrames: 0,
    movementSpeed: 0,
    openness: 0,
  };
}

function distance(a: NormalizedLandmark, b: NormalizedLandmark) {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z - b.z) * 0.65);
}

function isFingerExtended(hand: NormalizedLandmark[], tip: number, pip: number, wrist = 0) {
  return distance(hand[tip], hand[wrist]) > distance(hand[pip], hand[wrist]) * 1.08;
}

function detectGesture(hand: NormalizedLandmark[]): Gesture {
  const index = isFingerExtended(hand, 8, 6);
  const middle = isFingerExtended(hand, 12, 10);
  const ring = isFingerExtended(hand, 16, 14);
  const pinky = isFingerExtended(hand, 20, 18);
  const thumb = distance(hand[4], hand[9]) > distance(hand[3], hand[9]) * 1.16;
  const extendedCount = [thumb, index, middle, ring, pinky].filter(Boolean).length;
  const palmWidth = distance(hand[5], hand[17]);
  const pinchDistance = distance(hand[4], hand[8]);

  if (pinchDistance < palmWidth * 0.46 && extendedCount >= 2) {
    return "pinch";
  }

  if (index && !middle && !ring && !pinky) {
    return "indexOnly";
  }

  if (extendedCount >= 4) {
    return "openPalm";
  }

  if (extendedCount <= 1) {
    return "fist";
  }

  return "none";
}

function getHandOpenness(hand: NormalizedLandmark[]) {
  const palmWidth = Math.max(distance(hand[5], hand[17]), 0.001);
  const spread =
    FINGERTIP_INDICES.reduce((sum, index) => sum + distance(hand[index], hand[0]), 0) /
    FINGERTIP_INDICES.length;

  return THREE.MathUtils.clamp((spread / palmWidth - 1.15) / 1.55, 0, 1);
}

function setPresetTarget(
  target: THREE.Vector3,
  index: number,
  particle: Particle,
  preset: ParticlePreset,
  expansion: number,
) {
  const phase = particle.modelPhase;
  const angle = phase * TAU + index * 0.017;
  const radius = particle.modelRadius * expansion;

  if (preset === "galaxy") {
    const arm = (index % 4) * (TAU / 4);
    const swirl = angle * 2.8 + arm;
    target.set(Math.cos(swirl) * radius, Math.sin(swirl) * radius * 0.42, (phase - 0.5) * 0.55);
    return;
  }

  if (preset === "fireworks") {
    const theta = angle;
    const phi = Math.acos(2 * phase - 1);
    const burstRadius = (0.45 + (index % 37) / 37) * 1.65 * expansion;
    target.set(
      Math.sin(phi) * Math.cos(theta) * burstRadius,
      Math.sin(phi) * Math.sin(theta) * burstRadius,
      Math.cos(phi) * burstRadius,
    );
    return;
  }

  if (preset === "Saturn") {
    const ringParticle = index % 5 !== 0;
    const ringRadius = (ringParticle ? 1.15 + (index % 31) * 0.016 : 0.45 + phase * 0.28) * expansion;
    target.set(
      Math.cos(angle) * ringRadius,
      ringParticle ? Math.sin(angle * 3) * 0.045 : Math.sin(angle) * ringRadius,
      ringParticle ? Math.sin(angle) * ringRadius * 0.36 : Math.cos(angle * 1.2) * 0.35,
    );
    return;
  }

  const petals = 7;
  const petalRadius = (0.45 + Math.abs(Math.sin(angle * petals)) * 1.1) * expansion;
  target.set(
    Math.cos(angle) * petalRadius,
    Math.sin(angle) * petalRadius,
    Math.sin(angle * petals + phase * TAU) * 0.32,
  );
}

function updateBeamMesh(mesh: THREE.Mesh, start: THREE.Vector3, direction: THREE.Vector3, radius: number) {
  const normalized = direction.clone().normalize();
  const end = start.clone().add(normalized.clone().multiplyScalar(BEAM_LENGTH));
  const midpoint = start.clone().add(end).multiplyScalar(0.5);

  mesh.position.copy(midpoint);
  mesh.scale.set(radius, BEAM_LENGTH, radius);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normalized);
}

function buildStarfield() {
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(STAR_COUNT * 3);
  const colors = new Float32Array(STAR_COUNT * 3);
  const color = new THREE.Color();

  for (let index = 0; index < STAR_COUNT; index += 1) {
    const positionIndex = index * 3;
    positions[positionIndex] = (Math.random() - 0.5) * 22;
    positions[positionIndex + 1] = (Math.random() - 0.5) * 14;
    positions[positionIndex + 2] = -5 - Math.random() * 8;
    color.setHSL(0.52 + Math.random() * 0.22, 0.75, 0.45 + Math.random() * 0.35);
    colors[positionIndex] = color.r;
    colors[positionIndex + 1] = color.g;
    colors[positionIndex + 2] = color.b;
  }

  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return geometry;
}

function buildPointCloudGeometry(count: number) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
  return geometry;
}

function updateGalaxyPointCloud(
  geometry: THREE.BufferGeometry,
  count: number,
  center: THREE.Vector3,
  size: number,
  rotation: number,
  armExpansion: number,
  coreCompression: number,
  elapsed: number,
  dust: boolean,
) {
  const positions = geometry.getAttribute("position") as THREE.BufferAttribute;
  const colors = geometry.getAttribute("color") as THREE.BufferAttribute;
  const color = new THREE.Color();
  const cos = Math.cos(rotation);
  const sin = Math.sin(rotation);

  for (let index = 0; index < count; index += 1) {
    const seed = (index * 16807) % 2147483647;
    const phase = ((seed % 10000) / 10000);
    const arm = index % 5;
    const radiusSeed = ((seed * 48271) % 10000) / 10000;
    const radius = Math.pow(radiusSeed, dust ? 0.78 : 1.45) * size;
    const swirl = radius * (dust ? 2.0 : 2.9) * armExpansion;
    const jitter = dust ? 0.34 : 0.08;
    const armAngle = arm * (TAU / 5) + phase * 0.8 + swirl + elapsed * (dust ? 0.04 : 0.08);
    const compressedRadius = THREE.MathUtils.lerp(radius, radius * 0.18, coreCompression);
    const localX = Math.cos(armAngle) * compressedRadius + (phase - 0.5) * jitter * size;
    const localY =
      Math.sin(armAngle) * compressedRadius * 0.54 +
      ((((seed * 69621) % 10000) / 10000) - 0.5) * jitter * size;
    const localZ =
      ((((seed * 32117) % 10000) / 10000) - 0.5) *
      (dust ? 0.42 : 0.18) *
      size *
      (1 - coreCompression * 0.5);
    const x = localX * cos - localY * sin;
    const y = localX * sin + localY * cos;
    const positionIndex = index * 3;

    positions.setXYZ(positionIndex / 3, center.x + x, center.y + y, center.z + localZ);

    const coreGlow = 1 - THREE.MathUtils.clamp(compressedRadius / Math.max(size, 0.001), 0, 1);
    const hue = dust ? 0.72 + phase * 0.18 : 0.54 + phase * 0.22;
    const lightness = dust ? 0.32 + coreGlow * 0.18 : 0.48 + coreGlow * 0.35;
    color.setHSL(hue % 1, dust ? 0.82 : 0.95, lightness);
    colors.setXYZ(positionIndex / 3, color.r, color.g, color.b);
  }

  positions.needsUpdate = true;
  colors.needsUpdate = true;
  geometry.computeBoundingSphere();
}

function buildGlowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;

  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas 2D context is unavailable.");
  }

  const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 58);
  gradient.addColorStop(0, "rgba(255,255,255,1)");
  gradient.addColorStop(0.22, "rgba(136,232,255,0.9)");
  gradient.addColorStop(0.52, "rgba(112,117,255,0.35)");
  gradient.addColorStop(1, "rgba(0,0,0,0)");

  context.fillStyle = gradient;
  context.fillRect(0, 0, 128, 128);

  const texture = new THREE.CanvasTexture(canvas);
  texture.needsUpdate = true;
  return texture;
}

function createPostProcessingPipeline(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
) {
  try {
    const composer = new EffectComposer(renderer);
    const renderPass = new RenderPass(scene, camera);
    renderPass.clear = true;
    renderPass.clearColor = new THREE.Color(SPACE_BLACK);
    renderPass.clearAlpha = 1;
    const bloomPass = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.38, 0.22, 0.18);
    const cinematicPass = new ShaderPass(CinematicShader);

    composer.addPass(renderPass);
    composer.addPass(bloomPass);
    composer.addPass(cinematicPass);

    return { bloomPass, cinematicPass, composer };
  } catch (caughtError) {
    console.warn("Postprocessing disabled; using direct renderer fallback.", caughtError);
    return null;
  }
}

export default function App() {
  const appRef = useRef<HTMLElement | null>(null);
  const hostRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const handsRef = useRef<Hands | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationRef = useRef<number | null>(null);
  const trackingFrameRef = useRef<number | null>(null);
  const particlesRef = useRef(createParticles());
  const handStatesRef = useRef<HandState[]>(createHandStates());
  const presetRef = useRef<ParticlePreset>("galaxy");
  const baseColorRef = useRef("#66f4ff");
  const densityRef = useRef(0.82);
  const cameraScaleRef = useRef(1);
  const [status, setStatus] = useState<TrackerStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [preset, setPreset] = useState<ParticlePreset>("galaxy");
  const [baseColor, setBaseColor] = useState("#66f4ff");
  const [density, setDensity] = useState(0.82);
  const [cameraScale, setCameraScale] = useState(1);

  useEffect(() => {
    presetRef.current = preset;
  }, [preset]);

  useEffect(() => {
    baseColorRef.current = baseColor;
  }, [baseColor]);

  useEffect(() => {
    densityRef.current = density;
  }, [density]);

  useEffect(() => {
    cameraScaleRef.current = cameraScale;
  }, [cameraScale]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) {
      return undefined;
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(SPACE_BLACK);
    scene.fog = new THREE.FogExp2(SPACE_BLACK, 0.055);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
    camera.position.z = 8;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO));
    renderer.autoClear = false;
    renderer.setClearColor(SPACE_BLACK, 1);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.92;
    host.appendChild(renderer.domElement);

    const particleGeometry = new THREE.BufferGeometry();
    const positions = new Float32Array(MAX_PARTICLES * 3);
    const colors = new Float32Array(MAX_PARTICLES * 3);
    const glowPositions = new Float32Array(MAX_PARTICLES * 3);
    const glowColors = new Float32Array(MAX_PARTICLES * 3);

    particleGeometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    particleGeometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const glowGeometry = new THREE.BufferGeometry();
    glowGeometry.setAttribute("position", new THREE.BufferAttribute(glowPositions, 3));
    glowGeometry.setAttribute("color", new THREE.BufferAttribute(glowColors, 3));

    const particleMaterial = new THREE.PointsMaterial({
      map: buildGlowTexture(),
      size: 0.16,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
    });
    const glowMaterial = new THREE.PointsMaterial({
      map: buildGlowTexture(),
      size: 0.54,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
    });
    const starfieldGeometry = buildStarfield();
    const starfieldMaterial = new THREE.PointsMaterial({
      size: 0.026,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
    });
    const starfield = new THREE.Points(starfieldGeometry, starfieldMaterial);

    const fadeScene = new THREE.Scene();
    const fadeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const fadePlane = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.MeshBasicMaterial({
        color: SPACE_BLACK,
        transparent: true,
        opacity: 0.045,
        depthWrite: false,
        depthTest: false,
      }),
    );
    fadeScene.add(fadePlane);
    let postProcessing = createPostProcessingPipeline(renderer, scene, camera);

    const points = new THREE.Points(particleGeometry, particleMaterial);
    const glowPoints = new THREE.Points(glowGeometry, glowMaterial);
    const beamGeometry = new THREE.CylinderGeometry(1, 1, 1, 24, 1, true);
    const beamCoreMaterial = new THREE.MeshBasicMaterial({
      color: 0xbdf8ff,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const beamAuraMaterial = new THREE.MeshBasicMaterial({
      color: 0x744dff,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const beamCore = new THREE.Mesh(beamGeometry, beamCoreMaterial);
    const beamAura = new THREE.Mesh(beamGeometry.clone(), beamAuraMaterial);
    const beamCores = [beamCore];
    const beamAuras = [beamAura];

    for (let index = 1; index < MAX_HANDS; index += 1) {
      beamCores.push(new THREE.Mesh(beamGeometry.clone(), beamCoreMaterial.clone()));
      beamAuras.push(new THREE.Mesh(beamGeometry.clone(), beamAuraMaterial.clone()));
    }

    const galaxyGeometry = buildPointCloudGeometry(GALAXY_STAR_COUNT);
    const galaxyDustGeometry = buildPointCloudGeometry(GALAXY_DUST_COUNT);
    const galaxyMaterial = new THREE.PointsMaterial({
      map: buildGlowTexture(),
      size: 0.075,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
    });
    const galaxyDustMaterial = new THREE.PointsMaterial({
      map: buildGlowTexture(),
      size: 0.16,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
    });
    const galaxyPoints = new THREE.Points(galaxyGeometry, galaxyMaterial);
    const galaxyDust = new THREE.Points(galaxyDustGeometry, galaxyDustMaterial);

    scene.add(starfield);
    scene.add(glowPoints);
    scene.add(points);
    beamAuras.forEach((beam) => scene.add(beam));
    beamCores.forEach((beam) => scene.add(beam));
    scene.add(galaxyDust);
    scene.add(galaxyPoints);

    const ambientGlow = new THREE.PointLight(0x76e4ff, 4.8, 18);
    ambientGlow.position.set(0, 0, 4);
    scene.add(ambientGlow);

    const resize = () => {
      const width = host.clientWidth;
      const height = host.clientHeight;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO));
      renderer.setSize(width, height, false);
      postProcessing?.composer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO));
      postProcessing?.composer.setSize(width, height);
      postProcessing?.bloomPass.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };
    let modelRotation = 0;
    let rotationVelocity = 0.006;
    const modelTarget = new THREE.Vector3();
    const galaxyCenter = new THREE.Vector3();
    const cameraTarget = new THREE.Vector3(0, 0, 8);
    const lookTarget = new THREE.Vector3(0, 0, 0);
    const neutralLookTarget = new THREE.Vector3(0, 0, 0);
    const baseColorHsl = { h: 0.52, s: 0.95, l: 0.62 };
    const gl = renderer.getContext();
    const samplePixel = new Uint8Array(4);
    let frameCount = 0;
    let whiteFrameCount = 0;

    const isPostProcessingWhiteFrame = () => {
      const canvas = renderer.domElement;
      const samples = [
        [4, 4],
        [Math.max(4, canvas.width - 5), 4],
        [4, Math.max(4, canvas.height - 5)],
        [Math.max(4, canvas.width - 5), Math.max(4, canvas.height - 5)],
      ];

      let whiteCorners = 0;
      samples.forEach(([x, y]) => {
        gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, samplePixel);
        if (samplePixel[0] > 235 && samplePixel[1] > 235 && samplePixel[2] > 235) {
          whiteCorners += 1;
        }
      });

      return whiteCorners >= 3;
    };

    const animate = () => {
      animationRef.current = requestAnimationFrame(animate);
      const particles = particlesRef.current;
      const handStates = handStatesRef.current;
      const color = new THREE.Color();
      const baseColorValue = new THREE.Color(baseColorRef.current);
      baseColorValue.getHSL(baseColorHsl);
      const visibleHands = handStates.filter((state) => state.palmCenter);
      const hasTwoHands = visibleHands.length >= 2 && visibleHands[0].palmCenter && visibleHands[1].palmCenter;
      const firstPalm = hasTwoHands ? visibleHands[0].palmCenter : null;
      const secondPalm = hasTwoHands ? visibleHands[1].palmCenter : null;
      const activeGalaxyCenter = firstPalm && secondPalm ? galaxyCenter.copy(firstPalm).add(secondPalm).multiplyScalar(0.5) : null;
      const distanceBetweenPalms = firstPalm && secondPalm ? firstPalm.distanceTo(secondPalm) : 10;
      const galaxyDistanceFactor = THREE.MathUtils.clamp((distanceBetweenPalms - 0.8) / 4.2, 0, 1);
      const combinedMovement = hasTwoHands
        ? THREE.MathUtils.clamp((visibleHands[0].movementSpeed + visibleHands[1].movementSpeed) * 8.5, 0, 1.3)
        : 0;
      const averageOpenness =
        visibleHands.reduce((sum, state) => sum + state.openness, 0) / Math.max(visibleHands.length, 1);
      const expansion = THREE.MathUtils.lerp(0.58, 2.25, visibleHands.length > 0 ? averageOpenness : 0.62);
      const movementRotation = visibleHands.reduce((sum, state) => sum + state.movementSpeed, 0);
      const bothFists = visibleHands.length >= 2 && visibleHands.every((state) => state.gesture === "fist");
      const bothOpen = visibleHands.length >= 2 && visibleHands.every((state) => state.gesture === "openPalm");
      const galaxyCompression = bothFists ? 0.9 : THREE.MathUtils.clamp(0.38 - averageOpenness * 0.38, 0, 0.38);
      const galaxyArmExpansion = THREE.MathUtils.lerp(0.78, bothOpen ? 2.1 : 1.65, averageOpenness);
      const galaxyStrength = hasTwoHands ? 0.55 + galaxyDistanceFactor * 0.25 + combinedMovement * 0.25 : 0;
      const activeParticles = Math.max(160, Math.floor(MAX_PARTICLES * densityRef.current));
      const presetValue = presetRef.current;

      rotationVelocity = THREE.MathUtils.lerp(rotationVelocity, 0.004 + movementRotation * 0.22, 0.08);
      modelRotation += rotationVelocity;
      particleGeometry.setDrawRange(0, activeParticles);
      glowGeometry.setDrawRange(0, activeParticles);
      if (postProcessing) {
        postProcessing.cinematicPass.uniforms.time.value = performance.now() * 0.001;
        postProcessing.bloomPass.strength = THREE.MathUtils.lerp(
          postProcessing.bloomPass.strength,
          0.34 + galaxyStrength * 0.2,
          0.06,
        );
        postProcessing.bloomPass.radius = THREE.MathUtils.lerp(
          postProcessing.bloomPass.radius,
          0.18 + averageOpenness * 0.12,
          0.06,
        );
      }
      cameraTarget.set(
        Math.sin(modelRotation * 0.32) * 0.22 + (activeGalaxyCenter?.x ?? 0) * 0.035,
        Math.cos(modelRotation * 0.26) * 0.14 + (activeGalaxyCenter?.y ?? 0) * 0.035,
        8 + Math.sin(modelRotation * 0.2) * 0.28,
      );
      camera.position.lerp(cameraTarget, 0.035);
      lookTarget.lerp(activeGalaxyCenter ?? neutralLookTarget, 0.035);
      camera.lookAt(lookTarget);

      starfield.rotation.z += 0.00045;
      starfield.rotation.x += 0.0002;

      particles.forEach((particle, index) => {
        const handState = handStates[particle.handIndex];
        const tip = handState.tips[particle.fingertipIndex];
        const tipSpeed = handState.speeds[particle.fingertipIndex] ?? 0;
        const speedBoost = THREE.MathUtils.clamp(tipSpeed * 15, 0, 1.8);
        const isActive = index < activeParticles;

        if (isActive) {
          setPresetTarget(modelTarget, index, particle, presetValue, expansion);
          const cos = Math.cos(modelRotation);
          const sin = Math.sin(modelRotation);
          particle.target.set(
            modelTarget.x * cos - modelTarget.y * sin,
            modelTarget.x * sin + modelTarget.y * cos,
            modelTarget.z + Math.sin(modelRotation + particle.modelPhase * TAU) * 0.12,
          );
        }

        if (!isActive) {
          particle.life = Math.max(0, particle.life - 0.04);
          particle.velocity.multiplyScalar(0.92);
        } else if (activeGalaxyCenter && particle.fingertipIndex % 2 === 0) {
          particle.orbit += 0.035 + galaxyDistanceFactor * 0.025 + speedBoost * 0.02;
          const spiralRadius = 0.55 + galaxyDistanceFactor * 0.95 + (index % 11) * 0.012;
          particle.target.set(
            activeGalaxyCenter.x + Math.cos(particle.orbit) * spiralRadius,
            activeGalaxyCenter.y + Math.sin(particle.orbit * 1.18) * spiralRadius * 0.48,
            activeGalaxyCenter.z + Math.sin(particle.orbit * 0.8) * 0.38,
          );
          particle.velocity.lerp(
            particle.target.clone().sub(particle.position).multiplyScalar(0.07 + galaxyDistanceFactor * 0.025),
            0.18,
          );
          particle.life = THREE.MathUtils.lerp(particle.life, 1, 0.08);
        } else if (handState.gesture === "fist" && handState.palmCenter) {
          particle.target.copy(handState.palmCenter).add(randomInSphere(0.08));
          particle.velocity.lerp(
            particle.target.clone().sub(particle.position).multiplyScalar(0.16),
            0.32,
          );
          particle.life = THREE.MathUtils.lerp(particle.life, 1, 0.18);
        } else if (handState.gesture === "pinch" && handState.pinchPoint) {
          particle.orbit += 0.04 + speedBoost * 0.04;
          particle.target.set(
            handState.pinchPoint.x + Math.cos(particle.orbit) * 0.28,
            handState.pinchPoint.y + Math.sin(particle.orbit * 1.4) * 0.24,
            handState.pinchPoint.z + Math.sin(particle.orbit) * 0.18,
          );
          particle.velocity.lerp(
            particle.target.clone().sub(particle.position).multiplyScalar(0.11),
            0.24,
          );
          particle.life = THREE.MathUtils.lerp(particle.life, 1, 0.14);
        } else if (handState.gesture === "indexOnly" && tip && particle.fingertipIndex === 1) {
          particle.target.lerp(tip, 0.72).add(randomInSphere(0.18 + speedBoost * 0.18));
          particle.velocity.lerp(
            particle.target.clone().sub(particle.position).multiplyScalar(0.12 + speedBoost * 0.06),
            0.26,
          );
          particle.velocity.add(randomInSphere(0.018 + speedBoost * 0.018));
          particle.life = THREE.MathUtils.lerp(particle.life, 1, 0.16);
        } else if (tip) {
          const orbitRadius = 0.08 + speedBoost * 0.08;
          particle.orbit += 0.025 + speedBoost * 0.035;
          modelTarget.set(
            tip.x + Math.cos(particle.orbit + particle.colorPhase * TAU) * orbitRadius,
            tip.y + Math.sin(particle.orbit * 1.3) * orbitRadius,
            tip.z + Math.sin(particle.orbit) * orbitRadius * 0.6,
          );
          particle.target.lerp(modelTarget, 0.22 + averageOpenness * 0.12);
          particle.velocity.lerp(
            particle.target.clone().sub(particle.position).multiplyScalar(0.06 + speedBoost * 0.025),
            0.16,
          );
          particle.life = THREE.MathUtils.lerp(particle.life, 1, 0.055 + speedBoost * 0.02);
        } else {
          particle.velocity.lerp(
            particle.target.clone().sub(particle.position).multiplyScalar(0.052 + movementRotation * 0.03),
            0.18,
          );
          particle.life = THREE.MathUtils.lerp(particle.life, 0.96, 0.08);
        }

        if (handState.burstFrames > 0 && handState.palmCenter) {
          const burst = particle.position.clone().sub(handState.palmCenter);
          if (burst.lengthSq() < 0.001) {
            burst.copy(randomInSphere(1));
          }
          particle.velocity.add(burst.normalize().multiplyScalar(0.08 + Math.random() * 0.14));
        }

        particle.position.add(particle.velocity);
        particle.velocity.multiplyScalar(0.9);

        const positionIndex = index * 3;
        positions[positionIndex] = particle.position.x;
        positions[positionIndex + 1] = particle.position.y;
        positions[positionIndex + 2] = particle.position.z;
        glowPositions[positionIndex] = particle.position.x;
        glowPositions[positionIndex + 1] = particle.position.y;
        glowPositions[positionIndex + 2] = particle.position.z;

        const hueFromRotation = (modelRotation / TAU + particle.colorPhase * 0.24 + speedBoost * 0.04) % 1;
        color.setHSL((baseColorHsl.h + hueFromRotation) % 1, 0.92, 0.58 + averageOpenness * 0.14);
        colors[positionIndex] = color.r * particle.life;
        colors[positionIndex + 1] = color.g * particle.life;
        colors[positionIndex + 2] = color.b * particle.life;
        glowColors[positionIndex] = color.r * particle.life;
        glowColors[positionIndex + 1] = color.g * particle.life;
        glowColors[positionIndex + 2] = color.b * particle.life;
      });

      handStates.forEach((handState, handIndex) => {
        const beamTip = handState.tips[1];
        const core = beamCores[handIndex];
        const aura = beamAuras[handIndex];
        const coreMaterial = core.material as THREE.MeshBasicMaterial;
        const auraMaterial = aura.material as THREE.MeshBasicMaterial;

        if (handState.burstFrames > 0) {
          handState.burstFrames -= 1;
        }

        if (handState.gesture === "indexOnly" && beamTip && handState.indexDirection) {
          updateBeamMesh(core, beamTip, handState.indexDirection, 0.018);
          updateBeamMesh(aura, beamTip, handState.indexDirection, 0.085);
          coreMaterial.opacity = THREE.MathUtils.lerp(coreMaterial.opacity, 0.9, 0.24);
          auraMaterial.opacity = THREE.MathUtils.lerp(auraMaterial.opacity, 0.28, 0.24);
        } else {
          coreMaterial.opacity = THREE.MathUtils.lerp(coreMaterial.opacity, 0, 0.18);
          auraMaterial.opacity = THREE.MathUtils.lerp(auraMaterial.opacity, 0, 0.18);
        }
      });

      if (hasTwoHands && firstPalm && secondPalm && activeGalaxyCenter) {
        const palmDelta = secondPalm.clone().sub(firstPalm);
        const handRotation = Math.atan2(palmDelta.y, palmDelta.x);
        const galaxySize = THREE.MathUtils.lerp(0.95, 3.9, galaxyDistanceFactor);
        const elapsed = performance.now() * 0.001;

        updateGalaxyPointCloud(
          galaxyGeometry,
          GALAXY_STAR_COUNT,
          activeGalaxyCenter,
          galaxySize,
          handRotation + modelRotation * 0.18,
          galaxyArmExpansion,
          galaxyCompression,
          elapsed,
          false,
        );
        updateGalaxyPointCloud(
          galaxyDustGeometry,
          GALAXY_DUST_COUNT,
          activeGalaxyCenter,
          galaxySize * 1.18,
          handRotation + modelRotation * 0.12,
          galaxyArmExpansion * 1.12,
          galaxyCompression * 0.76,
          elapsed,
          true,
        );
        galaxyMaterial.opacity = THREE.MathUtils.lerp(galaxyMaterial.opacity, 0.92, 0.13);
        galaxyDustMaterial.opacity = THREE.MathUtils.lerp(galaxyDustMaterial.opacity, 0.38, 0.1);
        galaxyMaterial.size = THREE.MathUtils.lerp(galaxyMaterial.size, 0.06 + combinedMovement * 0.025, 0.08);
        galaxyDustMaterial.size = THREE.MathUtils.lerp(galaxyDustMaterial.size, 0.14 + averageOpenness * 0.08, 0.08);
      } else {
        galaxyMaterial.opacity = THREE.MathUtils.lerp(galaxyMaterial.opacity, 0, 0.08);
        galaxyDustMaterial.opacity = THREE.MathUtils.lerp(galaxyDustMaterial.opacity, 0, 0.08);
      }

      particleGeometry.attributes.position.needsUpdate = true;
      particleGeometry.attributes.color.needsUpdate = true;
      glowGeometry.attributes.position.needsUpdate = true;
      glowGeometry.attributes.color.needsUpdate = true;

      renderer.setClearColor(SPACE_BLACK, 1);
      renderer.render(fadeScene, fadeCamera);

      if (postProcessing) {
        const activePostProcessing = postProcessing;
        try {
          activePostProcessing.composer.render();
          frameCount += 1;
          if (frameCount % 45 === 0) {
            whiteFrameCount = isPostProcessingWhiteFrame() ? whiteFrameCount + 1 : 0;
            if (whiteFrameCount >= 2) {
              console.warn("Postprocessing produced a white frame; switching to direct renderer fallback.");
              activePostProcessing.composer.dispose();
              activePostProcessing.cinematicPass.material.dispose();
              activePostProcessing.bloomPass.dispose();
              postProcessing = null;
              renderer.setClearColor(SPACE_BLACK, 1);
              renderer.clear(true, true, true);
              renderer.render(scene, camera);
            }
          }
        } catch (caughtError) {
          console.warn("Postprocessing render failed; switching to direct renderer fallback.", caughtError);
          activePostProcessing.composer.dispose();
          activePostProcessing.cinematicPass.material.dispose();
          activePostProcessing.bloomPass.dispose();
          postProcessing = null;
          renderer.setClearColor(SPACE_BLACK, 1);
          renderer.clear(true, true, true);
          renderer.render(scene, camera);
        }
      } else {
        renderer.setClearColor(SPACE_BLACK, 1);
        renderer.clear(true, true, true);
        renderer.render(scene, camera);
      }
    };

    resize();
    renderer.clear();
    animate();
    window.addEventListener("resize", resize);

    return () => {
      window.removeEventListener("resize", resize);
      if (animationRef.current !== null) {
        cancelAnimationFrame(animationRef.current);
      }
      scene.remove(starfield);
      scene.remove(points);
      scene.remove(glowPoints);
      beamCores.forEach((beam) => scene.remove(beam));
      beamAuras.forEach((beam) => scene.remove(beam));
      scene.remove(galaxyDust);
      scene.remove(galaxyPoints);
      fadeScene.remove(fadePlane);
      fadePlane.geometry.dispose();
      fadePlane.material.dispose();
      particleGeometry.dispose();
      glowGeometry.dispose();
      starfield.geometry.dispose();
      starfieldMaterial.dispose();
      beamCores.forEach((beam) => {
        beam.geometry.dispose();
        (beam.material as THREE.Material).dispose();
      });
      beamAuras.forEach((beam) => {
        beam.geometry.dispose();
        (beam.material as THREE.Material).dispose();
      });
      galaxyGeometry.dispose();
      galaxyDustGeometry.dispose();
      galaxyMaterial.map?.dispose();
      galaxyMaterial.dispose();
      galaxyDustMaterial.map?.dispose();
      galaxyDustMaterial.dispose();
      particleMaterial.map?.dispose();
      particleMaterial.dispose();
      glowMaterial.map?.dispose();
      glowMaterial.dispose();
      postProcessing?.bloomPass.dispose();
      postProcessing?.cinematicPass.material.dispose();
      postProcessing?.composer.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);

  useEffect(() => {
    const updateFullscreen = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };

    document.addEventListener("fullscreenchange", updateFullscreen);
    return () => {
      document.removeEventListener("fullscreenchange", updateFullscreen);
      stopCamera();
    };
  }, []);

  const updateFingertips = (results: Results) => {
    const host = hostRef.current;
    const handStates = handStatesRef.current;
    const hands = results.multiHandLandmarks?.slice(0, MAX_HANDS) ?? [];

    if (!host) {
      return;
    }

    handStates.forEach((handState, index) => {
      const hand = hands[index];

      if (!hand) {
        handState.previousGesture = handState.gesture;
        handState.gesture = "none";
        handState.tips = [];
        handState.previousTips = [];
        handState.speeds = [];
        handState.palmCenter = null;
        handState.indexDirection = null;
        handState.pinchPoint = null;
        handState.movementSpeed = 0;
        handState.openness = 0;
        return;
      }

      const nextTips = FINGERTIP_INDICES.map((landmarkIndex) =>
        landmarkToScenePoint(hand[landmarkIndex], host.clientWidth, host.clientHeight),
      );
      const palmCenter = new THREE.Vector3()
        .add(landmarkToScenePoint(hand[0], host.clientWidth, host.clientHeight))
        .add(landmarkToScenePoint(hand[5], host.clientWidth, host.clientHeight))
        .add(landmarkToScenePoint(hand[9], host.clientWidth, host.clientHeight))
        .add(landmarkToScenePoint(hand[17], host.clientWidth, host.clientHeight))
        .multiplyScalar(0.25);
      const indexBase = landmarkToScenePoint(hand[5], host.clientWidth, host.clientHeight);
      const indexDirection = nextTips[1].clone().sub(indexBase);
      const pinchPoint = landmarkToScenePoint(hand[4], host.clientWidth, host.clientHeight)
        .add(landmarkToScenePoint(hand[8], host.clientWidth, host.clientHeight))
        .multiplyScalar(0.5);
      const gesture = detectGesture(hand);
      const openness = getHandOpenness(hand);
      const previousTips = handState.tips.map((tip) => tip.clone());
      const smoothedTips = nextTips.map((target, tipIndex) => {
        const existing = handState.tips[tipIndex];
        return existing ? existing.clone().lerp(target, TIP_SMOOTHING) : target.clone();
      });
      const speeds = smoothedTips.map((tip, tipIndex) => {
        const previous = previousTips[tipIndex];
        return previous ? tip.distanceTo(previous) : 0;
      });

      handState.previousGesture = handState.gesture;
      handState.gesture = gesture;
      handState.previousTips = previousTips;
      handState.tips = smoothedTips;
      handState.speeds = speeds;
      handState.palmCenter = palmCenter;
      handState.indexDirection = indexDirection.lengthSq() > 0.001 ? indexDirection.normalize() : null;
      handState.pinchPoint = pinchPoint;
      handState.movementSpeed = speeds.reduce((sum, speed) => sum + speed, 0) / Math.max(speeds.length, 1);
      handState.openness = openness;

      if (gesture === "openPalm" && handState.previousGesture !== "openPalm") {
        handState.burstFrames = 18;
      }
    });
  };

  const runTrackingLoop = async () => {
    const video = videoRef.current;
    const hands = handsRef.current;

    if (!video || !hands) {
      return;
    }

    let isSending = false;
    let lastSentAt = 0;
    const minFrameInterval = 1000 / TARGET_TRACKING_FPS;

    const track = async () => {
      const now = performance.now();

      if (!isSending && now - lastSentAt >= minFrameInterval && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        isSending = true;
        lastSentAt = now;
        try {
          await hands.send({ image: video });
        } finally {
          isSending = false;
        }
      }

      trackingFrameRef.current = requestAnimationFrame(track);
    };

    trackingFrameRef.current = requestAnimationFrame(track);
  };

  const toggleFullscreen = async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
        return;
      }

      await appRef.current?.requestFullscreen();
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Fullscreen is unavailable.");
      if (status !== "running") {
        setStatus("error");
      }
    }
  };

  const startCamera = async () => {
    if (status === "loading" || status === "running") {
      return;
    }

    try {
      setStatus("loading");
      setError(null);

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) {
        throw new Error("Video element is unavailable.");
      }

      video.srcObject = stream;
      await video.play();

      const hands = new Hands({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
      });

      hands.setOptions({
        maxNumHands: MAX_HANDS,
        modelComplexity: 1,
        minDetectionConfidence: 0.72,
        minTrackingConfidence: 0.68,
        selfieMode: true,
      });
      hands.onResults(updateFingertips);
      handsRef.current = hands;

      await runTrackingLoop();
      setStatus("running");
    } catch (caughtError) {
      stopCamera();
      setStatus("error");
      setError(caughtError instanceof Error ? caughtError.message : "Unable to start camera.");
    }
  };

  const stopCamera = () => {
    if (trackingFrameRef.current !== null) {
      cancelAnimationFrame(trackingFrameRef.current);
      trackingFrameRef.current = null;
    }

    handsRef.current?.close();
    handsRef.current = null;

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;

    handStatesRef.current = createHandStates();

    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
    }
  };

  return (
    <main ref={appRef} className={`app-shell app-shell-${status} app-shell-cinematic`}>
      <video
        ref={videoRef}
        className="camera-feed"
        style={{ "--camera-scale": cameraScale } as CSSProperties}
        playsInline
        muted
      />
      <div ref={hostRef} className="particle-stage" />

      <button type="button" className="fullscreen-button" onClick={toggleFullscreen}>
        {isFullscreen ? "Exit fullscreen" : "Fullscreen"}
      </button>

      <aside className="control-panel" aria-label="Particle controls">
        <div className="preset-buttons" aria-label="Particle presets">
          {PRESETS.map((presetName) => (
            <button
              key={presetName}
              type="button"
              className={preset === presetName ? "active" : ""}
              onClick={() => setPreset(presetName)}
            >
              {presetName}
            </button>
          ))}
        </div>

        <label className="control-row">
          <span>Color</span>
          <input
            type="color"
            value={baseColor}
            onChange={(event) => setBaseColor(event.target.value)}
            aria-label="Base particle color"
          />
        </label>

        <label className="control-row">
          <span>Density</span>
          <input
            type="range"
            min="0.18"
            max="1"
            step="0.01"
            value={density}
            onChange={(event) => setDensity(Number(event.target.value))}
          />
        </label>

        <label className="control-row">
          <span>Camera</span>
          <input
            type="range"
            min="0.65"
            max="1.45"
            step="0.01"
            value={cameraScale}
            onChange={(event) => setCameraScale(Number(event.target.value))}
          />
        </label>
      </aside>

      <section className="hud" aria-label="Camera controls" hidden={status === "running"}>
        <div>
          <p className="eyebrow">Webcam hand tracking</p>
          <h1>Galaxy Generator</h1>
          {status === "idle" && (
            <p className="intro">
              Choose a particle preset, press start, then bring both palms into view to shape
              a spiral galaxy between your hands.
            </p>
          )}
        </div>

        <button type="button" onClick={startCamera} disabled={status === "loading"}>
          {status === "loading" ? "Starting camera..." : "Start camera"}
        </button>

        <p className={`status status-${status}`}>
          {status === "idle" && "Camera is off"}
          {status === "loading" && "Loading camera and hand model"}
          {status === "error" && error}
        </p>
      </section>
    </main>
  );
}
