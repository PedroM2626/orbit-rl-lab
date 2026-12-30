import { createJoinDialog } from './join.mjs';
import { createGenerateDialog, createPoller, MODULES, reportLines, routeText, sectionOf } from './courses.mjs';
import { makeRig, addEnemyFeet, contactShadow } from './rig.mjs';
import { analyzeRoute } from './analysis.mjs';
import { setupTraining } from './training.mjs';
import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { TransformControls } from './vendor/TransformControls.js';
import { collectibleVisible, runtimeEffects, RouteRecording, characterChoices, powerupItems, facingHeading, avatarPose, avatarStatus } from './runtime.mjs';
import {waterBox, moveWater, waterRectangle} from './authoring.mjs';
import {meshPrimitive, meshSetVertex, meshAddVertex, meshRemoveVertex, meshSetFace, meshAddFace, meshRemoveFace, meshScale, meshExtrude} from './mesh_authoring.mjs';
import { History, ChangeTracker, replaceLevel, selectionAfter, OBJECT_GROUPS } from './history.mjs';
import { Playback, SPEEDS, batches, speedLabel } from './playback.mjs';
import { Reloader } from './reloader.mjs';
import { STYLES, STYLE_ORDER, VIEW_MODES, VIEW_ORDER, CAMERA_MODES, CAMERA_ORDER, OVERLAYS, ENV_THEMES, ENV_THEME_ORDER, resolveStyle, resolveTheme } from './looks.mjs';
import { Look } from './look.mjs';
import { parseRoute, compatibility, summarize, actionsUpTo, stepsFor, divergence, RoutePlayer } from './route.mjs';

const $ = (id) => document.getElementById(id);
const groups = OBJECT_GROUPS;
const labels = { platforms: 'PLATFORM', meshes: 'MESH', collectibles: 'COLLECTIBLE', enemies: 'ENEMY', hazards: 'HAZARD', gravity_fields: 'GRAVITY', waypoints: 'WAYPOINT', switches: 'SWITCH', breakables: 'BREAKABLE', launchers: 'LAUNCH STAR' };
const icons = { platforms: '▱', meshes: '△', collectibles: '●', enemies: '◉', hazards: '▲', gravity_fields: '◎', waypoints: '◆', switches: '⬣', breakables: '▣', launchers: '✦' };
labels.refills = 'REFILL'; icons.refills = '◈';
labels.gravity_roads = 'GRAVITY BEAM'; icons.gravity_roads = '⇧';
labels.poles = 'POLE'; icons.poles = '│'; labels.hearts = 'HEART'; icons.hearts = '♥';
const groupTitles = { platforms: 'Platforms', meshes: 'Meshes', collectibles: 'Collectibles', enemies: 'Enemies', hazards: 'Hazards', gravity_fields: 'Gravity', waypoints: 'Waypoints', switches: 'Switches', breakables: 'Breakables', poles: 'Poles', hearts: 'Hearts', refills: 'Refills', launchers: 'Launch stars', gravity_roads: 'Gravity beams' };
const ROTATABLE = ['platforms', 'meshes', 'hazards', 'gravity_fields'];
const SCALABLE = ['platforms', 'meshes', 'hazards', 'breakables', 'enemies', 'collectibles', 'switches', 'waypoints', 'refills', 'hearts'];
const palette = { stone: 0x7790a3, metal: 0x7e9aab, wood: 0xb17b50, clock: 0x8f7956, clockwork: 0xa18a60, copper: 0xc1885c, gold: 0xdfbb5f, candy: 0xe8a6c9, cake: 0xe9c6b0, chocolate: 0x80584a, cookie: 0xc49a69, moon: 0x9babc4, lava_rock: 0x716582, ice: 0x8edadd, lava: 0xe86e44, grass: 0x6aaf8d, default: 0x5c8c9e };
let level = null, filename = '', selected = null, dirty = false, variant = '', showGravity = false, loadToken = 0;
let animate = true, elapsed = 0, sim = null, simBusy = false, lastStep = 0, statusTimer;
let transformMode = null, resumeAnimation = true;
let meshXray = true;
let avatarAnimation = true;
let showAuxiliary = false;
let recording = null, recordActive = false;
const history = new History(), tracker = new ChangeTracker(history);
const playback = new Playback();
const reloader = new Reloader(() => reloadSimulation(), { delay: 160 });
const logLines = [];
let applyingHistory = false, clipboard = null, dragging = null, episodeReward = 0, episodeCount = 0, pendingEdits = false;
let cameraMode = 'free', styleId = 'standard', viewId = 'shaded', themeId = 'auto', quality = 1, transformSpace = 'world', snapEnabled = false, snapStep = .5, toolPausedAnimation = false;
let needsRender = true;
const markDirtyRender = () => { needsRender = true; };
const hiddenIds = new Set(), lockedIds = new Set(), collapsedGroups = new Set();
const overlays = Object.fromEntries(Object.entries(OVERLAYS).map(([key, value]) => [key, value.default]));
let route = null, routePlayer = null, routeLine = null, routeCheck = null;
let prePlayLevel = null, simPrevious = null, reloadInfo = null, speedBeforeHeadless = null, replaying = false;
const perf = { fps: 0, frameMs: 0, stepsPerSecond: 0, stepsWindow: 0, windowStart: 0, lastDraw: 0, rendered: 0 };
const inspectorOpen = new Set();
const meshToolStates = new WeakMap();
let meshGuide = null, meshGuideOwner = null, meshGuideVertex = -1, meshGuideFace = -1;
function clearMeshGuide() {
  if (meshGuide) {meshGuideOwner.remove(meshGuide);disposeTree(meshGuide);}
  meshGuide=null;meshGuideOwner=null;
}
function meshToolState(object) {
  if (!meshToolStates.has(object)) meshToolStates.set(object, {vertex:0, face:0, undo:[], scale:[1,1,1], distance:1, newVertex:[0,0,0], newFace:[0,1,2]});
  return meshToolStates.get(object);
}
const keys = new Set();
const renderObjects = [];
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x0a1320, 0.0007);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setClearColor(0x09111e, 0);
$('canvas-host').append(renderer.domElement);
const camera = new THREE.PerspectiveCamera(48, 1, 0.05, 20000);
camera.position.set(25, 20, 30);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxDistance = 10000;
const transform = new TransformControls(camera, renderer.domElement);
transform.setSize(.8);
transform.setSpace('world');
scene.add(transform.getHelper());
transform.addEventListener('dragging-changed', event => {
  controls.enabled = !event.value && (!sim || cameraMode === 'free');
  if (event.value) {
    dragging = renderObjects.find(entry => selected?.group === entry.group && selected?.index === entry.index) || null;
    reloader.hold();
  } else {
    if (transformMode === 'scale' && dragging) commitScale(dragging);
    dragging = null; trackChange(); reloader.release(); updateInspector();
  }
});
transform.addEventListener('objectChange', () => {
  const object = selectedObject();
  const item = renderObjects.find(entry => selected?.group === entry.group && selected?.index === entry.index);
  if (!object || !item || transformMode === 'scale') return;       // scale is applied on release
  if (transformMode === 'translate') {
    const key = selected.group === 'gravity_fields' ? 'center' : 'position';
    if (selected.group === 'enemies' && object.patrol?.length) {
      const delta = item.node.position.clone().sub(item.basePosition);
      object.patrol = object.patrol.map(position => vec(position).add(delta).toArray());
    }
    if (selected.group === 'gravity_fields') {
      const delta = item.node.position.clone().sub(item.basePosition);
      if (object.region_center) object.region_center = vec(object.region_center).add(delta).toArray();
      if (object.end) object.end = vec(object.end).add(delta).toArray();
    }
    if (item.pathData) {
      const delta = item.node.position.clone().sub(item.basePosition);
      item.pathData.offset.add(delta);
      object.motion.path_offset = item.pathData.offset.toArray();
    } else object[key] = item.node.position.toArray();
    item.basePosition.copy(item.node.position);
  } else if (transformMode === 'rotate') {
    object.rotation = [item.node.rotation.x, item.node.rotation.y, item.node.rotation.z];
    item.baseQuaternion.copy(item.node.quaternion);
  }
  markDirty({ track: false, reload: false }); refreshSelection();
});
const ambient = new THREE.HemisphereLight(0xd6edff, 0x192e39, 2.8);
scene.add(ambient);
const sun = new THREE.DirectionalLight(0xffedcd, 3.4);
sun.position.set(40, 100, 50);
scene.add(sun);
const fill = new THREE.DirectionalLight(0x83b9ff, 1.7);
fill.position.set(-40, 20, -40);
scene.add(fill);
scene.add(sun.target);
const look = new Look({ scene, renderer, camera, ambient, sun, fill });
const world = new THREE.Group();
scene.add(world);
const signalGroup = new THREE.Group();
scene.add(signalGroup);
const dynamicLights = new THREE.Group();
scene.add(dynamicLights);
const effects = new THREE.Group();
scene.add(effects);
// Shared small geometries/materials reused across objects (never disposed by disposeTree).
const sharedGeo = new Map(), sharedMat = new Map();
const getSharedGeo = (key, make) => { if (!sharedGeo.has(key)) { const g = make(); g.userData.shared = true; sharedGeo.set(key, g); } return sharedGeo.get(key); };
const getSharedMat = (key, make) => { if (!sharedMat.has(key)) { const m = make(); m.userData.shared = true; sharedMat.set(key, m); } return sharedMat.get(key); };
const effectPool = new Map();
const tubeGeometry = new THREE.CylinderGeometry(1, 1, 1, 8);
const effectGeometry = { clone: new THREE.SphereGeometry(1, 10, 8), cloud: new THREE.BoxGeometry(1, 1, 1), jet: tubeGeometry, water: tubeGeometry, yoshi: new THREE.OctahedronGeometry(1), prominence: new THREE.OctahedronGeometry(1) };
const effectMaterials = {
  clone: new THREE.MeshStandardMaterial({ color: 0x8f4bcf, transparent: true, opacity: .8 }),
  cloud: new THREE.MeshStandardMaterial({ color: 0xedf6ff, transparent: true, opacity: .85 }),
  water: new THREE.MeshStandardMaterial({ color: 0x58c6ff, emissive: 0x174963, transparent: true, opacity: .8 }),
  yoshi: new THREE.MeshStandardMaterial({ color: 0x63d77a, roughness: .6 }),
  prominence: new THREE.MeshStandardMaterial({ color: 0xff883b, emissive: 0xbb3311, emissiveIntensity: .8 }),
  jet: new THREE.MeshStandardMaterial({ color: 0xff883b, emissive: 0xbb3311, emissiveIntensity: .8 })
};
const grid = new THREE.GridHelper(400, 80, 0x305467, 0x1e3448);
grid.material.transparent = true;
grid.material.opacity = 0.28;
scene.add(grid);
const selectionBox = new THREE.BoxHelper(new THREE.Object3D(), 0x9affdc);
selectionBox.visible = false;
scene.add(selectionBox);
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const clock = new THREE.Clock();
const player = new THREE.Group();
const bodyMaterial = new THREE.MeshStandardMaterial({ color: 0x5aa6f5, roughness: .65 });
const body = new THREE.Mesh(new THREE.CapsuleGeometry(.26, .35, 4, 8), bodyMaterial);
body.position.y = .47;
player.add(body);
const head = new THREE.Mesh(new THREE.SphereGeometry(.24, 12, 8), new THREE.MeshStandardMaterial({ color: 0xffd0a0 }));
head.position.y = .98;
player.add(head);
const hat = new THREE.Mesh(new THREE.SphereGeometry(.265, 12, 8, 0, Math.PI * 2, 0, Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0xeb5c61 }));
hat.position.y = 1.03;
player.add(hat);
const facingIndicator = new THREE.Mesh(new THREE.ConeGeometry(.16, .65, 5), new THREE.MeshBasicMaterial({ color: 0x95ffe0 }));
facingIndicator.rotation.x = Math.PI / 2;
facingIndicator.position.set(0, .12, 1.05);
player.add(facingIndicator);
const face = new THREE.Group();
player.add(face);
face.add(head, hat);
const nose = new THREE.Mesh(new THREE.SphereGeometry(.10, 8, 6), head.material);
nose.position.set(0, .98, .25); face.add(nose);
for (const x of [-.09, .09]) {
  const eye = new THREE.Mesh(new THREE.BoxGeometry(.045, .075, .035), new THREE.MeshBasicMaterial({color: 0x152938}));
  eye.position.set(x, 1.04, .222); face.add(eye);
}
const poseRig = makeRig(player, bodyMaterial, hat.material);
const footprint = contactShadow();
scene.add(footprint);
function updateAvatarPresentation(now) {
  if (!sim) return;
  const avatar = sim.avatar || {}, character = avatar.character || level.character || 'mario';
  const hatColors = {mario:0xeb5c61, luigi:0x49bf64, wario:0xffd64b, yoshi:0x64d37a};
  const bodyColors = {mario:0x5aa6f5, luigi:0x3155b7, wario:0x9451c6, yoshi:0x73dc8b};
  const metal = (avatar.metal_seconds || 0) !== 0 || avatar.power === 'metal';
  const ghost = (avatar.vanish_seconds || 0) !== 0 || ['boo', 'vanish'].includes(avatar.power);
  bodyMaterial.color.setHex(metal ? 0xa9bac9 : avatar.power === 'fire' ? 0xfff2df : bodyColors[character]);
  hat.material.color.setHex(metal ? 0xb4c7d4 : hatColors[character]);
  head.material.color.setHex(character === 'yoshi' ? 0x73dc8b : metal ? 0xb4c7d4 : 0xffd0a0);
  for (const material of [bodyMaterial, hat.material, head.material]) {
    material.metalness = metal ? .85 : 0; material.transparent = ghost; material.opacity = ghost ? .38 : 1;
  }
  hat.visible = character !== 'yoshi';
  player.scale.setScalar(avatar.power === 'mega' ? 1.2 / .45 : 1);
  const interpolation = replaying || playback.paused ? 0 : Math.min(.033, Math.max(0, now - lastStep) / 1000);
  const pose = avatarPose(sim, avatarAnimation, (sim.time || 0) + interpolation);
  face.position.set(0, pose.bob + .5 * (Math.cos(pose.lean) - 1), .5 * Math.sin(pose.lean));
  const full = resolveStyle(styleId).avatar === 'full';
  poseRig(sim, pose, (sim.time || 0) + interpolation, avatarAnimation, full, ghost);
  const view = sim.chase_camera;
  footprint.visible = full && view?.ground_distance < 5.9 && viewId === 'shaded';
  if (footprint.visible) {
    const normal = vec(view.ground_normal).normalize();
    const scale = avatar.power === 'mega' ? 1.2 : .45;
    const gap = Math.max(0, view.ground_distance - scale);
    footprint.position.copy(vec(sim.position)).addScaledVector(vec(sim.up), -view.ground_distance).addScaledVector(normal, .018);
    footprint.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1), normal);
    footprint.scale.setScalar(scale * 1.52 + gap * .09);
    footprint.material.uniforms.alpha.value = .46 * Math.max(0, 1 - gap / 5.5);
  }
  body.rotation.x = pose.lean; body.position.y = .51 + pose.bob;
  if (full) body.scale.set(.94, .83, .9);
  if (avatarAnimation && full && sim.pose_joints?.length === 15) {
    const hip = vec(sim.pose_joints[0]), neck = vec(sim.pose_joints[2]);
    body.position.copy(hip).lerp(neck, .27);
    body.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),neck.clone().sub(hip).normalize());
    face.position.copy(neck).add(new THREE.Vector3(0,-.90,0));
  } else {
    body.position.x = body.position.z = 0;
    body.rotation.set(pose.lean,0,0);
  }
  if (avatarAnimation && resolveStyle(styleId).animations === 'full') {
    const vertical = vec(sim.velocity || [0, 0, 0]).dot(vec(sim.up || [0, 1, 0]).normalize());
    const stretch = THREE.MathUtils.clamp(vertical * .018, -.14, .22);
    body.scale.multiply(new THREE.Vector3(1 - stretch * .5, 1 + stretch, 1 - stretch * .5));
  } else if (!full) body.scale.set(1, 1, 1);
}
player.visible = false;
scene.add(player);

function notify(message, error = false, duration = 4500) {
  logLine(error ? 'error' : 'info', message);
  $('status').textContent = message;
  $('status').style.borderColor = error ? '#985b53' : '#2d5353';
  $('status').style.color = error ? '#ffb9ae' : '#a8e4d6';
  $('status').classList.add('visible');
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => $('status').classList.remove('visible'), duration);
}

async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...options.headers } });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function vec(value, fallback = [0, 0, 0]) { return new THREE.Vector3(...(Array.isArray(value) ? value : fallback)); }
function isActive(object) { return !object.variants?.length || object.variants.includes(variant); }
function isStar(object) { return object.kind === 'star' || object.kind === 'grand_star'; }
function isAuxiliary(group, object) { return group === 'meshes' && /invisiblewall|invisiblepolygon|invisible.*collision/i.test(object.id || '') || group === 'hazards' && (object.kind === 'kill' || /deatharea/i.test(object.id || '')); }
function entryKey(group, object) { return `${group}:${object?.id ?? ''}`; }
function isHiddenInEditor(group, object) { return hiddenIds.has(entryKey(group, object)); }
function isLocked(group, object) { return lockedIds.has(entryKey(group, object)); }
function isVisibleEntry(group, object) { return isActive(object) && !isHiddenInEditor(group, object) && (group !== 'gravity_fields' || showGravity) && (!isAuxiliary(group, object) || showAuxiliary); }
function isWorldVisible(node) { for (let current = node; current; current = current.parent) if (!current.visible) return false; return true; }
function entries() { return groups.flatMap(group => (level?.[group] || []).map((object, index) => ({ group, object, index }))); }
function selectedObject() { return selected ? level?.[selected.group]?.[selected.index] : null; }
function currentVariant() { return level?.variants?.find(v => v.id === variant); }

function compilePath(motion) {
  if (!Array.isArray(motion?.path) || motion.path.length < 2 || !(motion.path_speed > 0)) return null;
  const points = motion.path.map(point => vec(point));
  const lengths = [0];
  for (let i = 1; i < points.length; i++) lengths.push(lengths[i - 1] + points[i].distanceTo(points[i - 1]));
  const total = lengths.at(-1);
  return total > 1e-6 ? { points, lengths, total, speed: motion.path_speed, phase: motion.path_phase || 0, loop: Boolean(motion.path_loop), ease: Boolean(motion.path_ease), once: Boolean(motion.path_once), offset: vec(motion.path_offset) } : null;
}

function samplePath(path, time) {
  const cycle = path.total * (path.loop ? 1 : 2);
  let distance = ((time * path.speed + path.phase) % cycle + cycle) % cycle;
  if (path.once) distance = Math.min(Math.max(time * path.speed + path.phase, 0), path.total);
  else if (!path.loop && distance > path.total) distance = path.total * 2 - distance;
  let low = 0, high = path.points.length - 1;
  while (high - low > 1) { const middle = (low + high) >> 1; if (path.lengths[middle] <= distance) low = middle; else high = middle; }
  const length = path.lengths[high] - path.lengths[low];
  const t = length > 1e-6 ? (distance - path.lengths[low]) / length : 0;
  return path.points[low].clone().lerp(path.points[high], path.ease ? t * t * (3 - 2 * t) : t).add(path.offset);
}

function disposeTree(root) {
  root.traverse(child => {
    if (child.geometry && !child.geometry.userData?.shared) child.geometry.dispose();
    if (Array.isArray(child.material)) child.material.forEach(m => { if (!m.userData?.shared) m.dispose(); });
    else if (child.material && !child.material.userData?.shared) child.material.dispose();
  });
}

function makeStar(radius) {
  const points = [];
  for (let i = 0; i < 10; i++) { const a = Math.PI / 2 + i * Math.PI / 5; const r = i % 2 ? radius * .46 : radius; points.push(new THREE.Vector2(Math.cos(a) * r, Math.sin(a) * r)); }
  const shape = new THREE.Shape(points);
  const geo = new THREE.ExtrudeGeometry(shape, { depth: radius * .28, bevelEnabled: true, bevelSize: radius * .08, bevelThickness: radius * .07, bevelSegments: 1, steps: 1 });
  geo.translate(0, 0, -radius * .14);
  return geo;
}

function meshFor({ group, object }) {
  let geometry, material;
  const root = new THREE.Group();
  const materialOptions = { roughness: .65, metalness: .08 };
  if (group === 'meshes') {
    geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute((object.vertices || []).flat(), 3));
    geometry.setIndex((object.triangles || []).flat());
    geometry.computeVertexNormals();
    material = new THREE.MeshStandardMaterial({ ...materialOptions, color: palette[object.material] || (object.motion ? 0xc69e69 : 0x829cab), side: THREE.DoubleSide, transparent: meshXray, opacity: meshXray ? .18 : 1, depthWrite: !meshXray });
    root.add(new THREE.Mesh(geometry, material));
    if (meshXray && look.wantsEdges() && (object.triangles?.length || 0) <= 40000) root.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 20), getSharedMat('meshEdge', () => new THREE.LineBasicMaterial({ color: 0x9cc6e6, transparent: true, opacity: .48 }))));
  } else if (group === 'platforms') {
    geometry = object.shape === 'sphere' ? new THREE.SphereGeometry(object.radius || 1, 32, 20) : new THREE.BoxGeometry(...(object.size || [2, .5, 2]));
    material = new THREE.MeshStandardMaterial({ ...materialOptions, color: palette[object.material] || palette.default });
    const mesh = new THREE.Mesh(geometry, material);
    root.add(mesh);
    if (look.wantsEdges()) root.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 25), getSharedMat('platEdge', () => new THREE.LineBasicMaterial({ color: 0xd8f9ff, transparent: true, opacity: .16 }))));
  } else if (group === 'collectibles') {
    if (isStar(object)) {
      geometry = makeStar(Math.max(.32, object.radius || .5));
      material = new THREE.MeshStandardMaterial({ color: 0xffe57c, emissive: 0x9d6712, emissiveIntensity: .5, roughness: .22, metalness: .55 });
    } else if (Object.values(powerupItems).flat().includes(object.kind) || ['cloud_flower', 'yoshi_egg'].includes(object.kind)) {
      const radius = Math.max(.25, object.radius || .4);
      const colors = {power_flower:0xff9fc2, feather_flower:0x83ccff, fire_flower:0xff683e, ice_flower:0x6fe8ff, bee_mushroom:0xffd542, boo_mushroom:0xdbe2ff, spring_mushroom:0xdd79fa, rock_mushroom:0x99a6ae, mega_mushroom:0xff9855, cloud_flower:0xf1f7ff, cap_mario:0xeb5c61, cap_luigi:0x49bf64, cap_wario:0xffd64b, metal_cap:0xa9bac9, vanish_cap:0x75a9f5, wing_cap:0xf98583, yoshi_egg:0xfaf8de, dash_pepper:0xf04431, blimp_fruit:0x6bcfff, bulb_berry:0xffca26};
      const color = colors[object.kind] || 0x8ce5b6;
      if (object.kind === 'yoshi_egg') {
        geometry = new THREE.SphereGeometry(radius, 20, 14);
        geometry.scale(.78, 1, .78);
        const spots = new THREE.MeshStandardMaterial({color:0x58c678});
        for (let i = 0; i < 6; ++i) {
          const a = i * Math.PI / 3;
          const spot = new THREE.Mesh(new THREE.SphereGeometry(radius * .24, 10, 8), spots);
          spot.position.set(.65 * radius * Math.cos(a), radius * (i%2 ? .32 : -.32), .65 * radius * Math.sin(a));
          root.add(spot);
        }
      } else if (['dash_pepper', 'blimp_fruit', 'bulb_berry'].includes(object.kind)) {
        geometry = new THREE.SphereGeometry(radius, 18, 14);
        if (object.kind === 'dash_pepper') {
          const attr = geometry.getAttribute('position');
          for (let i = 0; i < attr.count; ++i) {
            const y = attr.getY(i) / radius, taper = .57 + .34 * y;
            attr.setXYZ(i, attr.getX(i) * taper + radius * .24 * y * y, attr.getY(i), attr.getZ(i) * taper);
          }
          geometry.computeVertexNormals();
        }
        const leaf = new THREE.Mesh(new THREE.SphereGeometry(radius, 10, 6),
          new THREE.MeshStandardMaterial({color:0x46ad58}));
        leaf.scale.set(.48, .14, .24);
        leaf.rotation.z = .5;
        leaf.position.set(radius * .28, radius, 0);
        root.add(leaf);
      } else if (object.kind.endsWith('_mushroom') || object.kind.includes('cap')) {
        geometry = new THREE.SphereGeometry(radius, 10, 6, 0, Math.PI*2, 0, Math.PI/2);
        const stem = new THREE.Mesh(new THREE.CylinderGeometry(radius*.3,radius*.35,radius*.6,8),new THREE.MeshStandardMaterial({color:0xffe9d5})); stem.position.y=-radius*.2;root.add(stem);
      } else if (object.kind.includes('flower')) {
        geometry = new THREE.SphereGeometry(radius*.5,8,6);
        for (let i=0;i<6;i++) {const petal = new THREE.Mesh(new THREE.SphereGeometry(radius*.4,6,4),new THREE.MeshStandardMaterial({color}));petal.position.set(Math.cos(i*Math.PI/3)*radius*.7,Math.sin(i*Math.PI/3)*radius*.7,0);root.add(petal);}
      } else geometry = new THREE.OctahedronGeometry(radius);
      material = new THREE.MeshStandardMaterial({color,emissive:color,emissiveIntensity:.12,roughness:.45});
    } else {
      const radius = Math.max(.14, object.radius || .25);
      geometry = new THREE.CylinderGeometry(radius, radius, radius * .3, 12);
      geometry.rotateX(Math.PI / 2);
      const coinStyle = { cloud_flower: [0xf1f7ff, 0x748ca8], yoshi_egg: [0x7fed8b, 0x17652a], finish: [0x74ecc2, 0x155944], nozzle_hover: [0x62baff, 0x194775], nozzle_rocket: [0xf87a75, 0x7a2020], nozzle_turbo: [0xb1b3b9, 0x414752], red_coin: [0xf77270, 0x7c1911], purple_coin: [0xb06cf5, 0x3f1d7a], blue_coin: [0x4da3ff, 0x123f7a] }[object.kind] || [0xffd265, 0x7c5d11];
      material = new THREE.MeshStandardMaterial({ color: coinStyle[0], emissive: coinStyle[1], emissiveIntensity: .3, metalness: .6, roughness: .3 });
    }
    root.add(new THREE.Mesh(geometry, material));
  } else if (group === 'poles') {
    geometry = new THREE.CylinderGeometry(Math.min(.16, object.radius || .16), Math.min(.16, object.radius || .16), object.height || 4, 10);
    geometry.translate(0, (object.height || 4) / 2, 0);
    root.add(new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ ...materialOptions, color: 0xd9d4c4 })));
  } else if (group === 'gravity_roads') {
    const axis = vec(object.axis || [0, 1, 0]).normalize(), length = object.length || 25, radius = Math.max(.4, object.radius || 2.5);
    const orient = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis);
    const holder = new THREE.Group();
    holder.quaternion.copy(orient);
    holder.position.copy(axis.clone().multiplyScalar(-length / 2));
    // Outer translucent light-field volume at the TRUE radius (was previously a tiny 0.12 m cylinder!)
    const outer = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 24, 1, true), new THREE.MeshBasicMaterial({ color: 0x38d4ff, transparent: true, opacity: .20, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }));
    outer.userData.beamPulse = .20;
    holder.add(outer);
    // Bright glowing inner core
    const core = new THREE.Mesh(new THREE.CylinderGeometry(radius * .42, radius * .42, length, 16, 1, false), new THREE.MeshBasicMaterial({ color: 0xaef4ff, transparent: true, opacity: .55, depthWrite: false, blending: THREE.AdditiveBlending }));
    core.userData.beamPulse = .55;
    holder.add(core);
    // End cap rings & periodic energy rings along the beam
    const ringGeo = getSharedGeo(`beamRing:${radius.toFixed(2)}`, () => new THREE.TorusGeometry(radius, Math.max(.08, radius * .045), 8, 28));
    const ringMat = getSharedMat('beamRingMat', () => new THREE.MeshBasicMaterial({ color: 0x8beeff, transparent: true, opacity: .72, blending: THREE.AdditiveBlending, depthWrite: false }));
    const ringCount = Math.max(2, Math.min(10, Math.round(length / 7) + 1));
    for (let i = 0; i < ringCount; i++) {
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = Math.PI / 2;
      ring.position.y = -length / 2 + (length * i) / (ringCount - 1);
      holder.add(ring);
    }
    // Transport direction cone pointing along -axis
    const arrow = new THREE.Mesh(getSharedGeo('beamArrow', () => new THREE.ConeGeometry(.55, 1.35, 10)), getSharedMat('beamArrowMat', () => new THREE.MeshBasicMaterial({ color: 0xdafbff, transparent: true, opacity: .9 })));
    arrow.rotation.x = Math.PI;
    arrow.position.y = length * .15;
    holder.add(arrow);
    // Halo sprite glow at entry and midpoint in Detailed mode
    if (look.style.glow) {
      const entryGlow = look.glowSprite(0x4de0ff, radius * 3.8, .55);
      entryGlow.position.y = length / 2;
      holder.add(entryGlow);
      const midGlow = look.glowSprite(0x38cfff, radius * 4.4, .35);
      holder.add(midGlow);
    }
    root.add(holder);
  } else if (group === 'launchers') {
    root.add(new THREE.Mesh(makeStar(.7), new THREE.MeshStandardMaterial({ color: 0x70e8ff, emissive: 0x126580, emissiveIntensity: .7 })));
    const points = (object.path || []).map(p => vec(p).sub(vec(object.position)));
    if (points.length > 1) root.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color: 0x70e8ff, transparent: true, opacity: .6 })));
  } else if (group === 'refills') {
    root.add(new THREE.Mesh(new THREE.OctahedronGeometry(Math.max(.25, (object.radius || .5) * .5)), new THREE.MeshStandardMaterial({ color: 0x42ccff, emissive: 0x146184, emissiveIntensity: .5 })));
  } else if (group === 'hearts') {
    geometry = new THREE.SphereGeometry(Math.max(.2, (object.radius || .5) * .6), 14, 10);
    root.add(new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0xff6f9c, emissive: 0x8a1f45, emissiveIntensity: .4, roughness: .4 })));
  } else if (group === 'enemies') {
    const r = object.radius || .45;
    const behavior = (object.galaxy_ai || object.actor_ai)?.behavior || object.kind;
    const stone = ['thwomp','whomp','crusher','tox_box','lamp_trap'].includes(behavior);
    const ghost = ['ghost','big_boo','telesa'].includes(behavior);
    const flying = ['swoop','fly_guy','klepto','book'].includes(behavior);
    const aquatic = ['fish','shark','gesso','eel','manta','surf_geso'].includes(behavior);
    const spiked = ['spiny','urchin','pokey','amp'].includes(behavior);
    const rolling = ['rolling','bobomb','chomp','lava_bubble','homing_killer','magnum_killer'].includes(behavior);
    if (!stone && !ghost && !flying && !aquatic && !rolling && !spiked) addEnemyFeet(root, r);
    const tint = stone ? 0x72788e : ghost ? 0xdce7ff : aquatic ? 0x46abc5 : spiked ? 0xe39a24 :
      flying ? 0x8764bf : rolling ? 0x47485c : object.kind === 'boss' ? 0xb56ab8 : 0xd47c6c;
    geometry = stone ? new THREE.BoxGeometry(r * 1.6, r * 2, r * (behavior === 'whomp' ? .8 : 1.6)) : new THREE.SphereGeometry(r, 14, 10);
    material = new THREE.MeshStandardMaterial({color: tint, roughness: .76, transparent: ghost, opacity: ghost ? .76 : 1});
    if (flying || aquatic) {
      for (const sign of [-1,1]) {
        const wing = new THREE.Mesh(new THREE.SphereGeometry(1, 10, 7), material);
        wing.scale.set(r * .84, r * .12, r * .48);
        wing.position.x = sign * r;
        wing.userData.flap = sign * (flying ? 1 : .4);
        root.add(wing);
      }
    }
    if (spiked) {
      const spikes = new THREE.MeshStandardMaterial({color: 0xffe986, roughness:.65});
      for (let i = 0; i < 8; i++) {
        const angle = i * Math.PI / 4;
        const spike = new THREE.Mesh(new THREE.ConeGeometry(r * .17, r * .5, 5), spikes);
        spike.position.set(-Math.sin(angle) * r, Math.cos(angle) * r, 0);
        spike.rotation.z = angle;
        root.add(spike);
      }
    }
    root.add(new THREE.Mesh(geometry, material));
    for (const x of [-1, 1]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(r * .13, 6, 4), new THREE.MeshBasicMaterial({ color: 0xffe6cd }));
      eye.position.set(x * r * .3, r * .18, r * (behavior === 'whomp' ? .42 : stone ? .82 : .93));
      root.add(eye);
    }
  } else if (group === 'hazards') {
    if (object.kind === 'fire_bar' && object.fire_bar) {
      const fb = object.fire_bar;
      const sticks = Math.max(1, fb.sticks || 1), balls = Math.max(1, fb.balls || 5);
      const r = Math.max(.22, fb.sensor_radius || .35), startDist = fb.stick_distance || 1.4, step = fb.ball_spacing || 1, lift = fb.lift || .5;
      const hub = new THREE.Mesh(getSharedGeo('fbHub', () => new THREE.CylinderGeometry(.55, .65, .6, 12)), getSharedMat('fbHubMat', () => new THREE.MeshStandardMaterial({ color: 0x3b3340, metalness: .65, roughness: .4 })));
      root.add(hub);
      const spinner = new THREE.Group();
      spinner.position.y = lift;
      spinner.userData.fireBarSpin = { speed: fb.angular_speed || 1, phase: fb.phase || 0 };
      const ballGeo = getSharedGeo('fbBall', () => new THREE.SphereGeometry(1, 10, 8));
      const ballMat = getSharedMat('fbBallMat', () => new THREE.MeshBasicMaterial({ color: 0xff8a24 }));
      const coreMat = getSharedMat('fbCoreMat', () => new THREE.MeshBasicMaterial({ color: 0xffe46b }));
      for (let s = 0; s < sticks; s++) {
        const ang = (s * Math.PI * 2) / sticks;
        const dx = Math.cos(ang), dz = Math.sin(ang);
        for (let b = 0; b < balls; b++) {
          const dist = startDist + b * step;
          const ball = new THREE.Mesh(ballGeo, b % 2 ? ballMat : coreMat);
          ball.scale.setScalar(r);
          ball.position.set(dx * dist, 0, dz * dist);
          spinner.add(ball);
        }
        const barLen = startDist + (balls - 1) * step;
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(r * .25, r * .25, barLen, 6), ballMat);
        rod.rotation.z = Math.PI / 2;
        rod.rotation.y = -ang;
        rod.position.set(dx * barLen / 2, 0, dz * barLen / 2);
        spinner.add(rod);
      }
      root.add(spinner);
      if (look.style.glow) root.add(look.glowSprite(0xff6b24, (startDist + balls * step) * .9, .35));
    } else if (object.kind === 'flame_jet' && object.flame_jet) {
      const fj = object.flame_jet;
      const range = Math.max(1, fj.range || 8), rad = Math.max(.35, fj.radius || 1);
      const isSteam = /steam/i.test(object.source?.class || '');
      const dir = vec(fj.direction || [0, 1, 0]).normalize();
      const base = new THREE.Mesh(getSharedGeo('jetBase', () => new THREE.CylinderGeometry(.55, .75, .5, 10)), getSharedMat('jetBaseMat', () => new THREE.MeshStandardMaterial({ color: isSteam ? 0x5c7385 : 0x4b2b20, roughness: .7 })));
      root.add(base);
      const jetGroup = new THREE.Group();
      jetGroup.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      const cone = new THREE.Mesh(new THREE.CylinderGeometry(rad * 1.15, rad * .38, range, 14, 1, true), new THREE.MeshBasicMaterial({ color: isSteam ? 0xbcecff : 0xff6224, transparent: true, opacity: isSteam ? .42 : .62, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }));
      cone.position.y = range / 2;
      jetGroup.add(cone);
      jetGroup.userData.jetCycle = { grow: fj.grow_seconds ?? .5, full: fj.full_seconds ?? 1, shrink: fj.shrink_seconds ?? .5, rest: fj.rest_seconds ?? 1.5 };
      root.add(jetGroup);
      if (look.style.glow) { const g = look.glowSprite(isSteam ? 0x8fdcff : 0xff7b30, rad * 4, .4); g.position.copy(dir.clone().multiplyScalar(range * .35)); root.add(g); }
    } else if (object.kind === 'lava_prominence' && object.lava_prominence) {
      const lp = object.lava_prominence;
      const pts = (lp.path || []).map(p => vec(p).sub(vec(object.position)));
      if (pts.length > 1) {
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), getSharedMat('lpPathMat', () => new THREE.LineBasicMaterial({ color: 0xff9b38, transparent: true, opacity: .82 })));
        line.userData.hazardPath = true;
        line.visible = Boolean(overlays.hazardPaths);
        root.add(line);
      }
      const core = new THREE.Group();
      core.userData.prominencePath = { pts, speed: lp.speed || 18, wait: lp.wait_frames || 90 };
      core.add(new THREE.Mesh(getSharedGeo('lpBall', () => new THREE.SphereGeometry(1.15, 14, 10)), getSharedMat('lpMat', () => new THREE.MeshBasicMaterial({ color: 0xffa638 }))));
      core.add(new THREE.Mesh(getSharedGeo('lpHalo', () => new THREE.SphereGeometry(1.85, 12, 8)), getSharedMat('lpHaloMat', () => new THREE.MeshBasicMaterial({ color: 0xff4210, transparent: true, opacity: .35, blending: THREE.AdditiveBlending, depthWrite: false }))));
      if (look.style.glow) core.add(look.glowSprite(0xff6b24, 6.5, .6));
      if (pts.length) core.position.copy(pts[0]);
      root.add(core);
    } else {
      geometry = new THREE.BoxGeometry(...(object.size || [2, .2, 2]));
      material = new THREE.MeshStandardMaterial({ color: object.kind === 'kill' ? 0x6b2f88 : 0xef6550, emissive: object.kind === 'kill' ? 0x260d38 : 0x662319, emissiveIntensity: .45, transparent: true, opacity: object.kind === 'kill' ? .38 : .72, roughness: .5 });
      root.add(new THREE.Mesh(geometry, material));
      if (look.wantsEdges() || object.kind === 'kill') root.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry), getSharedMat(object.kind === 'kill' ? 'killEdge' : 'hazEdge', () => new THREE.LineBasicMaterial({ color: object.kind === 'kill' ? 0xc084fc : 0xffba84, transparent: true, opacity: .5 }))));
    }
  } else if (group === 'switches') {
    const radius = object.radius || .45;
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, .12, 20), new THREE.MeshStandardMaterial({ color: 0x4b9dff, emissive: 0x16407a, emissiveIntensity: .7, roughness: .4 }));
    root.add(pad);
    const region = new THREE.Mesh(new THREE.SphereGeometry(radius + .45, 16, 10), new THREE.MeshBasicMaterial({ color: 0x6db7ff, wireframe: true, transparent: true, opacity: .1, depthWrite: false }));
    root.add(region);
  } else if (group === 'breakables') {
    geometry = new THREE.BoxGeometry(...(object.size || [.8, .6, .8]));
    material = new THREE.MeshStandardMaterial({ color: object.kind === 'crystal' ? 0x98ddff : 0xe0a26b, emissive: 0x253748, emissiveIntensity: .5, transparent: true, opacity: .82, roughness: .6 });
    root.add(new THREE.Mesh(geometry, material));
    root.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({ color: 0xffd9a8 })));
  } else if (group === 'waypoints') {
    const color = object.respawn ? 0xf2a65a : object.spawn ? 0x63d7e8 : 0xb59cf5;
    const region = new THREE.Mesh(new THREE.SphereGeometry(object.radius || 1, 16, 10), new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: .14, depthWrite: false }));
    root.add(region);
    const marker = new THREE.Mesh(new THREE.OctahedronGeometry(.38), new THREE.MeshStandardMaterial({ color: 0xb59cf5, emissive: 0x493477, emissiveIntensity: .65, roughness: .35 }));
    marker.position.y = .65;
    root.add(marker);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(.55, .045, 6, 24), new THREE.MeshBasicMaterial({ color }));
    ring.rotation.x = Math.PI / 2;
    ring.position.y = .08;
    root.add(ring);
    if (object.spawn && object.respawn) {
      const spawnRing = new THREE.Mesh(new THREE.TorusGeometry(.7, .035, 6, 24), new THREE.MeshBasicMaterial({ color: 0x63d7e8 }));
      spawnRing.rotation.x = Math.PI / 2;
      spawnRing.position.y = .08;
      root.add(spawnRing);
    }
  } else {
    const shape = object.region_shape || 'sphere';
    const half = object.half_extents || [1, 1, 1];
    if (shape !== 'unlimited') {
      geometry = shape === 'box' ? new THREE.BoxGeometry(...half.map(n => n * 2)) : shape === 'cylinder' ? new THREE.CylinderGeometry(object.radius || 5, object.radius || 5, half[1] * 2, 24, 1, false) : new THREE.SphereGeometry(object.radius || 5, 24, 12);
      material = new THREE.MeshBasicMaterial({ color: object.kind === 'uniform' ? 0xb68eea : 0x81c8f0, wireframe: true, transparent: true, opacity: .16, depthWrite: false });
      const region = new THREE.Mesh(geometry, material); region.userData.gravityRegion = true; root.add(region);
    }
    const dot = new THREE.Mesh(new THREE.SphereGeometry(.2, 8, 6), new THREE.MeshBasicMaterial({ color: 0x9de4ff }));
    root.add(dot);
    if (object.kind === 'segment' && object.end) {
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineBasicMaterial({ color: 0x9de4ff }));
      line.userData.gravitySegment = true; root.add(line);
    }
    if (object.kind === 'uniform' && object.vector) {
      const direction = vec(object.vector).normalize().multiplyScalar(object.inverse ? -1 : 1);
      const arrow = new THREE.ArrowHelper(direction, new THREE.Vector3(), 3, 0xcda9ff, .5, .24);
      arrow.userData.gravityArrow = true; root.add(arrow);
    }
  }
  root.position.copy(vec(group === 'gravity_fields' ? object.center : object.position));
  root.rotation.set(...(object.rotation || [0, 0, 0]));
  if (group === 'gravity_fields') updateGravityVisual(root, object);
  return root;
}

function updateGravityVisual(node, object) {
  const inverse = node.quaternion.clone().invert();
  for (const child of node.children) {
    if (child.userData.gravityRegion) child.position.copy(vec(object.region_center || object.center).sub(node.position).applyQuaternion(inverse));
    if (child.userData.gravitySegment) {
      const end = vec(object.end).sub(node.position).applyQuaternion(inverse);
      const positions = child.geometry.attributes.position; positions.setXYZ(1, end.x, end.y, end.z); positions.needsUpdate = true; child.geometry.computeBoundingSphere();
    }
    if (child.userData.gravityArrow) child.setDirection(vec(object.vector).normalize().multiplyScalar(object.inverse ? -1 : 1).applyQuaternion(inverse));
  }
}

function rebuildScene(keepSelection = true) {
  for (const option of [...$('add-kind').querySelectorAll('[data-powerup]')]) option.remove();
  for (const kind of powerupItems[level?.physics_profile] || []) { const option = document.createElement('option'); option.value = kind; option.textContent = kind.replaceAll('_', ' '); option.dataset.powerup = '1'; $('add-kind').append(option); }

  transform.detach();
  clearMeshGuide();
  look.meshXray = meshXray;
  world.children.forEach(disposeTree);
  world.clear();
  renderObjects.length = 0;
  for (const entry of entries()) {
    const node = meshFor(entry);
    const pathData = ['platforms', 'meshes'].includes(entry.group) ? compilePath(entry.object.motion) : null;
    if (pathData) node.position.copy(samplePath(pathData, 0));
    node.userData.entry = entry;
    node.traverse(child => { child.userData.entry = entry; });
    node.visible = isVisibleEntry(entry.group, entry.object);
    look.decorate(node, entry);
    world.add(node);
    renderObjects.push({ ...entry, node, pathData, basePosition: node.position.clone(), baseQuaternion: node.quaternion.clone() });
  }
  const current = currentVariant();
  const spawnWaypoint = current?.spawn_waypoint && level.waypoints?.find(object => object.id === current.spawn_waypoint && object.spawn && isActive(object));
  const spawnPosition = current?.spawn !== undefined ? current.spawn?.position || [0, 1, 0] : spawnWaypoint?.position || level.spawn?.position || [0, 1, 0];
  const spawn = new THREE.Group();
  const marker = new THREE.Mesh(new THREE.ConeGeometry(.4, .9, 5), new THREE.MeshStandardMaterial({ color: 0x81f0ce, emissive: 0x24594c }));
  marker.rotation.z = Math.PI;
  marker.position.y = .9;
  spawn.add(marker);
  spawn.userData.spawn = true;
  spawn.position.copy(vec(spawnPosition));
  world.add(spawn);
  const routePoints = (current?.reward?.route || level.reward?.route)?.points;
  if (Array.isArray(routePoints) && routePoints.length > 1) {
    const routeLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(routePoints.map(point => vec(point))), new THREE.LineBasicMaterial({ color: 0xf5c84c }));
    routeLine.userData.route = true;
    world.add(routeLine);
  }
  for (const body of level.water || []) {
    if (!isActive(body)) continue;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(body.vertices.flat(), 3));
    geometry.setIndex(body.triangles.flat());
    const surface = look.waterSurface(geometry);
    surface.userData.water = true;
    surface.userData.waterBody = body;
    world.add(surface);
  }
  rebuildSignalLinks();
  rebuildDynamicLights();
  if (!keepSelection) selected = null;
  refreshSelection();
  renderList();
  updateInspector();
  markDirtyRender();
}

// Draws 3D lines connecting switch_areas, signal_logic relays, and signal consumers.
function rebuildSignalLinks() {
  signalGroup.children.forEach(disposeTree);
  signalGroup.clear();
  if (!level || !overlays.signals) return;
  const emitters = new Map(), consumers = new Map();
  const addTo = (map, sig, pt, kind) => { if (!sig) return; if (!map.has(sig)) map.set(sig, []); map.get(sig).push({ pt, kind }); };
  for (const sw of level.switch_areas || []) if (sw.position && sw.signal) addTo(emitters, sw.signal, sw.position, 'switch');
  for (const item of renderObjects) {
    const o = item.object, p = o.position || o.center;
    if (!p) continue;
    if (o.signal) addTo(emitters, o.signal, p, item.group);
    if (o.require_signal) addTo(consumers, o.require_signal, p, 'require');
    if (o.block_signal) addTo(consumers, o.block_signal, p, 'block');
    if (o.disappear_signal) addTo(consumers, o.disappear_signal, p, 'disappear');
    if (o.sleep_signal) addTo(consumers, o.sleep_signal, p, 'sleep');
    if (o.lava_prominence?.signal) addTo(consumers, o.lava_prominence.signal, p, 'hazard');
  }
  const byColor = new Map();
  const pushSeg = (hex, a, b) => { if (!byColor.has(hex)) byColor.set(hex, []); byColor.get(hex).push(a[0], a[1], a[2], b[0], b[1], b[2]); };
  const colorOf = { require: 0x4ade80, block: 0xf87171, disappear: 0x38bdf8, sleep: 0xfacc15, hazard: 0xff8a24 };
  for (const [sig, list] of consumers) {
    const srcs = emitters.get(sig);
    if (!srcs?.length) continue;
    for (const src of srcs) for (const dst of list) pushSeg(colorOf[dst.kind] || 0xfacc15, src.pt, dst.pt);
  }
  for (const [hex, coords] of byColor) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(coords, 3));
    signalGroup.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: .78, depthTest: false })));
  }
}

// Adds up to 6 local PointLights in Detailed style for emissive landmarks (GravityLightRoad, GrandStar, LavaMiniSunPlanet).
function rebuildDynamicLights() {
  dynamicLights.children.forEach(c => { dynamicLights.remove(c); c.dispose?.(); });
  if (!level || !resolveStyle(styleId).glow) return;
  let used = 0;
  const addLight = (pos, color, intensity, distance) => {
    if (used >= 6 || !pos) return;
    const pl = new THREE.PointLight(color, intensity, distance, 1.4);
    pl.position.copy(vec(pos));
    dynamicLights.add(pl);
    used++;
  };
  for (const r of level.gravity_roads || []) addLight(r.position, 0x4de0ff, 22, Math.max(45, (r.length || 25) * 1.4));
  for (const c of level.collectibles || []) if (isStar(c)) addLight(c.position, 0xffe27a, 18, 40);
  for (const so of level.source_objects || []) {
    if (/LavaMiniSunPlanet/i.test(so.class || so.name || '') && Array.isArray(so.position)) {
      const s = so.unit_scale || 0.01;
      addLight(so.position.map(v => v * s), 0xff6b24, 38, 120);
    }
  }
}

function refreshSelection() {
  const found = renderObjects.find(o => selected && o.group === selected.group && o.index === selected.index);
  selectionBox.visible = Boolean(found?.node.visible);
  if (found) selectionBox.setFromObject(found.node);
  const supportsMode = found && !isLocked(found.group, found.object) && (transformMode === 'translate' || transformMode === 'rotate' && ROTATABLE.includes(found.group) || transformMode === 'scale' && SCALABLE.includes(found.group));
  if (supportsMode && found.node.visible) {
    transform.setMode(transformMode);
    if (transform.object !== found.node) transform.attach(found.node);
  } else if (transform.object) transform.detach();
  if (found?.group === 'meshes') {
    const object=found.object, state=meshToolState(object);
    state.vertex=Math.max(0,Math.min(state.vertex,(object.vertices?.length||1)-1));
    state.face=Math.max(0,Math.min(state.face,(object.triangles?.length||1)-1));
    if (meshGuideOwner===found.node && meshGuideVertex===state.vertex && meshGuideFace===state.face) return;
    clearMeshGuide();
    const guide=new THREE.Group();
    const face=object.triangles?.[state.face], vertex=object.vertices?.[state.vertex];
    if (face?.every(i=>object.vertices?.[i]?.length===3)) {
      const geometry=new THREE.BufferGeometry(); geometry.setAttribute('position',new THREE.Float32BufferAttribute(face.flatMap(i=>object.vertices[i]),3));
      const highlight=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({color:0xffc85c,side:THREE.DoubleSide,transparent:true,opacity:.5,depthTest:false,depthWrite:false}));
      highlight.renderOrder=20; guide.add(highlight);
    }
    if (vertex?.length===3) {
      const marker=new THREE.Mesh(new THREE.SphereGeometry(.14,10,8),new THREE.MeshBasicMaterial({color:0x81f0ce,depthTest:false}));
      marker.position.fromArray(vertex); marker.renderOrder=21; guide.add(marker);
    }
    found.node.add(guide);
    meshGuide=guide;meshGuideOwner=found.node;meshGuideVertex=state.vertex;meshGuideFace=state.face;
  } else clearMeshGuide();
}

function setTransformMode(mode) {
  // Gizmos freeze the preview animation so the base pose can be edited; while the
  // simulation runs the simulator owns the motion and there is nothing to freeze.
  if (mode && !sim && !toolPausedAnimation) { resumeAnimation = animate; animate = false; toolPausedAnimation = true; }
  if (!mode && toolPausedAnimation) { animate = resumeAnimation; toolPausedAnimation = false; }
  transformMode = mode;
  $('animate-button').classList.toggle('active', animate);
  for (const button of document.querySelectorAll('#tool-group [data-tool]')) button.classList.toggle('active', (button.dataset.tool === 'select' && !mode) || button.dataset.tool === mode);
  refreshSelection(); updateInspector();
}
const setTool = tool => setTransformMode(tool === 'select' ? null : tool);

function applyTransformSnap() {
  transform.setTranslationSnap(snapEnabled ? snapStep : null);
  transform.setRotationSnap(snapEnabled ? THREE.MathUtils.degToRad(15) : null);
  transform.setScaleSnap(snapEnabled ? .1 : null);
  transform.setSpace(transformSpace);
  $('space-button').textContent = transformSpace === 'world' ? 'World' : 'Local';
}

const roundTo = value => Math.round(value * 1000) / 1000;
function commitScale(item) {
  const { node, object, group } = item;
  const factor = node.scale.clone(); node.scale.set(1, 1, 1);
  if (factor.distanceToSquared(new THREE.Vector3(1, 1, 1)) < 1e-10) return;
  const uniform = Math.max(.01, (factor.x + factor.y + factor.z) / 3), axes = factor.toArray();
  const scaled = (values, fallback) => (values || fallback).map((v, i) => Math.max(.01, roundTo(v * axes[i])));
  try {
    if (group === 'platforms' && object.shape === 'sphere') object.radius = Math.max(.01, roundTo((object.radius || 1) * uniform));
    else if (group === 'platforms') object.size = scaled(object.size, [2, .5, 2]);
    else if (group === 'hazards' || group === 'breakables') object.size = scaled(object.size, [2, .2, 2]);
    else if (group === 'meshes') meshScale(object, axes);
    else if (object.radius !== undefined) object.radius = Math.max(.01, roundTo(object.radius * uniform));
    else return;
    markDirty(); rebuildScene();
  } catch (error) { notify(error.message, true); rebuildScene(); }
}

function renderList() {
  const filter = $('search').value.toLowerCase();
  const list = $('object-list');
  list.replaceChildren();
  const all = entries();
  $('object-count').textContent = all.length;
  const byGroup = new Map();
  for (const entry of all) {
    const name = entry.object.id || `${entry.group}_${entry.index}`;
    if (!`${name} ${entry.object.kind || ''} ${entry.group}`.toLowerCase().includes(filter)) continue;
    if (!byGroup.has(entry.group)) byGroup.set(entry.group, []);
    byGroup.get(entry.group).push(entry);
  }
  for (const [group, items] of byGroup) {
    const section = document.createElement('div');
    section.className = 'tree-group' + (collapsedGroups.has(group) && !filter ? ' closed' : '');
    const head = document.createElement('button'); head.className = 'tree-head'; head.setAttribute('aria-expanded', String(!section.classList.contains('closed')));
    head.innerHTML = '<span class="caret">▾</span>'; head.append(document.createTextNode(groupTitles[group] || group));
    const count = document.createElement('span'); count.className = 'count'; count.textContent = items.length; head.append(count);
    head.addEventListener('click', () => { if (collapsedGroups.has(group)) collapsedGroups.delete(group); else collapsedGroups.add(group); renderList(); });
    const body = document.createElement('div'); body.className = 'tree-items'; section.append(head, body);
    for (const entry of items) {
      const { object, index } = entry;
      const name = object.id || `${group}_${index}`;
      const isSelected = selected?.group === group && selected?.index === index;
      const row = document.createElement('div');
      row.className = 'object-row' + (isSelected ? ' selected' : '') + (isHiddenInEditor(group, object) ? ' hidden-in-editor' : '');
      row.role = 'treeitem'; row.tabIndex = 0;
      row.setAttribute('aria-selected', String(isSelected));
      row.style.opacity = isActive(object) ? isAuxiliary(group, object) && !showAuxiliary ? '.48' : '1' : '.36';
      if (isAuxiliary(group, object)) row.title = 'Auxiliary volume: use Volumes to show it. Its collision stays active in the simulator.';
      const icon = document.createElement('span');
      icon.className = 'object-icon';
      icon.textContent = isStar(object) ? '★' : icons[group];
      icon.style.color = group === 'collectibles' ? ({ red_coin: '#f98f84', purple_coin: '#b88cf5', blue_coin: '#6db7ff' }[object.kind] || '#ffd775') : group === 'enemies' ? '#e28b7e' : group === 'gravity_fields' ? '#8dcce7' : group === 'waypoints' ? '#b59cf5' : group === 'switches' ? '#6db7ff' : group === 'breakables' ? '#e0a26b' : '#8fadc4';
      const label = document.createElement('span'); label.className = 'name'; label.textContent = name;
      const toggle = (symbol, active, title, action) => {
        const button = document.createElement('button'); button.className = 'row-toggle' + (active ? ' on' : ''); button.textContent = symbol; button.title = title;
        button.addEventListener('click', event => { event.stopPropagation(); action(); }); return button;
      };
      const key = entryKey(group, object);
      row.append(icon, label,
        toggle(lockedIds.has(key) ? '🔒' : '🔓', lockedIds.has(key), 'Lock: not selectable in the viewport', () => { if (lockedIds.has(key)) lockedIds.delete(key); else lockedIds.add(key); refreshSelection(); renderList(); }),
        toggle(hiddenIds.has(key) ? '◌' : '👁', hiddenIds.has(key), 'Hide in the editor view (the simulator still sees it)', () => { if (hiddenIds.has(key)) hiddenIds.delete(key); else hiddenIds.add(key); renderList(); }));
      row.addEventListener('click', () => select(entry));
      row.addEventListener('dblclick', () => { select(entry); focusSelection(); });
      row.addEventListener('keydown', event => { if (event.key === 'Enter') select(entry); });
      body.append(row);
    }
    list.append(section);
  }
}

function select(entry) {
  selected = entry ? { group: entry.group, index: entry.index } : null;
  syncTracker();
  refreshSelection();
  renderList();
  updateInspector();
}

// Every edit funnels through here. `track` records an undo step; `reload` asks the
// running simulation (if any) to rebuild from the edited level.
function markDirty(options = {}) {
  dirty = true;
  $('save-button').textContent = 'Save level •';
  if (options.track !== false) trackChange();
  if (options.reload !== false) requestReload();
}
function syncTracker() { tracker.syncObject(selectedObject()); tracker.syncRoot(level); updateHistoryButtons(); }
function trackChange() {
  if (!level || applyingHistory) return;
  if (selected) tracker.commitObject(selected.group, selected.index, selectedObject());
  else tracker.commitRoot(level);
  updateHistoryButtons();
}
function recordStructural(op) { history.record(op); syncTracker(); }
function updateHistoryButtons() {
  for (const [action, enabled] of [['undo', history.canUndo], ['redo', history.canRedo]]) document.querySelectorAll(`[data-action="${action}"]`).forEach(button => { button.disabled = !enabled; });
}
function applyHistory(redo) {
  const op = redo ? history.redo(level) : history.undo(level);
  if (!op) return;
  applyingHistory = true;
  try {
    selected = selectionAfter(op, !redo);
    if (op.type === 'root' && op.key === 'variants') updateVariantOptions();
    syncTracker(); rebuildScene();
  } finally { applyingHistory = false; }
  markDirty({ track: false });
  logLine('edit', `${redo ? 'Redo' : 'Undo'}: ${op.type === 'set' ? `edit ${op.group}[${op.index}]` : op.type === 'root' ? `edit ${op.key}` : op.type === 'level' ? op.name : `${op.type} ${op.group}`}`);
}

function makeField(label, value, onChange, options = {}) {
  const wrap = document.createElement('label');
  wrap.className = 'field';
  const title = document.createElement('span');
  title.textContent = label;
  wrap.append(title);
  if (Array.isArray(value)) {
    const row = document.createElement('div');
    row.className = 'vector-input';
    for (let i = 0; i < 3; i++) {
      const axis = document.createElement('div');
      axis.className = 'axis-input';
      const axisLabel = document.createElement('b'); axisLabel.textContent = ['X', 'Y', 'Z'][i];
      const input = document.createElement('input'); input.type = 'number'; input.step = options.step || '.1'; input.value = value[i] ?? 0;
      input.setAttribute('aria-label', `${label} ${['X', 'Y', 'Z'][i]}`);
      let committed = value[i];
      const commit = () => { const next = [...value]; next[i] = Number(input.value); if (Number.isFinite(next[i]) && next[i] !== committed) { committed = next[i]; value=next; onChange(next); } };
      input.addEventListener('change', commit);
      input.addEventListener('blur', commit);
      axis.append(axisLabel, input); row.append(axis);
    }
    wrap.append(row);
  } else {
    const input = document.createElement('input');
    input.type = typeof value === 'number' ? 'number' : 'text';
    if (input.type === 'number') input.step = options.step || '.1';
    input.value = value ?? '';
    let committed = value;
    const commit = () => {
      const next = input.type === 'number' ? Number(input.value) : input.value;
      if (next !== committed && (input.type !== 'number' || Number.isFinite(next))) { committed = next; onChange(next); }
    };
    input.addEventListener('change', commit);
    input.addEventListener('blur', commit);
    wrap.append(input);
  }
  return wrap;
}

function meshTools(panel, object) {
  const state=meshToolState(object), details=document.createElement('details');
  details.className='json-panel'; details.dataset.tool='Mesh modeling'; details.open=inspectorOpen.has('Mesh modeling');
  const title=document.createElement('summary'); title.textContent='Mesh modeling'; details.append(title); panel.append(details);
  const note=document.createElement('p'); note.className='empty'; note.textContent='Local coordinates · green vertex · gold face. Alt-click a mesh face to select its nearest vertex. Undo keeps the last eight mesh edits.'; details.append(note);
  const capture=()=>structuredClone({vertices:object.vertices,triangles:object.triangles,...(object.surfaces===undefined?{}:{surfaces:object.surfaces})});
  const restore=before=>{object.vertices=before.vertices;object.triangles=before.triangles;if(before.surfaces===undefined)delete object.surfaces;else object.surfaces=before.surfaces;};
  const edit=fn=>{
    const before=capture();
    try { fn(); state.undo.push(before); if(state.undo.length>8)state.undo.shift(); markDirty(); rebuildScene(); }
    catch(error) {restore(before);notify(error.message,true);updateInspector();refreshSelection();}
  };
  const button=(label,fn,disabled=false)=>{const b=document.createElement('button');b.textContent=label;b.disabled=disabled;b.addEventListener('click',fn);details.append(b);};
  const field=(label,value,fn,step)=>details.append(makeField(label,value,fn,{step}));
  const choose=(kind,length)=>{
    state[kind]=Math.max(0,Math.min(state[kind],length-1));
    field(`${kind==='vertex'?'Vertex':'Face'} index · 0–${Math.max(0,length-1)}`,state[kind],next=>{
      if (!Number.isSafeInteger(next)||next<0||next>=length) {notify('Choose an existing integer index',true);updateInspector();return;}
      state[kind]=next;updateInspector();refreshSelection();
    },'1');
  };
  choose('vertex',object.vertices?.length||0);
  if(object.vertices?.[state.vertex]) {
    field('Vertex · local meters',object.vertices[state.vertex],next=>edit(()=>meshSetVertex(object,state.vertex,next)));
    button('Remove unused vertex',()=>edit(()=>meshRemoveVertex(object,state.vertex)));
  }
  field('New vertex · local meters',state.newVertex,next=>{state.newVertex=next;});
  button('Add vertex',()=>edit(()=>{state.vertex=meshAddVertex(object,state.newVertex);}));
  choose('face',object.triangles?.length||0);
  if(object.triangles?.[state.face]) {
    field('Face · vertex indices',object.triangles[state.face],next=>edit(()=>meshSetFace(object,state.face,next)),'1');
    field('Extrusion · meters',state.distance,next=>{state.distance=next;});
    button('Extrude selected face',()=>edit(()=>meshExtrude(object,state.face,state.distance)));
    button('Remove face',()=>edit(()=>meshRemoveFace(object,state.face)));
  }
  field('New face · vertex indices',state.newFace,next=>{state.newFace=next;},'1');
  button('Add face',()=>edit(()=>{state.face=meshAddFace(object,state.newFace);}));
  field('Scale local geometry · factors',state.scale,next=>{state.scale=next;});
  button('Apply geometry scale',()=>edit(()=>meshScale(object,state.scale)));
  button('Undo mesh edit',()=>{const before=state.undo.pop();if(before){restore(before);markDirty();rebuildScene();}},!state.undo.length);
}

// The sections of a generated course: pick one, and make it anew while the rest is kept.
const sectionMaker = createPoller(api, '/api/section', { interval: 100 });
let sectionPick = 0, sectionBusy = false;
function sectionTools(panel) {
  const sections = level.metadata?.sections;
  if (!Array.isArray(sections) || !sections.length) return;
  const owner = sectionOf(level, selectedObject());
  if (selected && owner < 0) return;
  if (owner >= 0) sectionPick = owner;
  sectionPick = Math.min(sectionPick, sections.length - 1);
  const details = el('details', { className: 'json-panel section-tools', open: true }, el('summary', { textContent: 'Course sections' }));
  const which = el('select', { ariaLabel: 'Section', disabled: owner >= 0 }), kind = el('select', { ariaLabel: 'New kind of section' });
  sections.forEach((section, i) => which.append(el('option', { value: String(i), textContent: `${i + 1} · ${MODULES[section.kind] || section.kind}` })));
  for (const [id, label] of Object.entries(MODULES)) kind.append(el('option', { value: id, textContent: label }));
  const difficulty = el('input', { type: 'range', min: 0, max: 1, step: .05, ariaLabel: 'Difficulty asked' }), shown = el('output');
  const show = () => { shown.textContent = Number(difficulty.value).toFixed(2); };
  const fill = () => { which.value = String(sectionPick); kind.value = sections[sectionPick].kind; difficulty.value = sections[sectionPick].difficulty; show(); };
  which.addEventListener('change', () => { sectionPick = Number(which.value); fill(); });
  difficulty.addEventListener('input', show);
  const make = el('button', { textContent: sectionBusy ? 'Making…' : 'Regenerate this section', disabled: sectionBusy, title: 'The other sections keep their shape and your edits. Undo brings the old section back.' });
  make.addEventListener('click', () => regenerateSection(sectionPick, kind.value, Number(difficulty.value)));
  details.append(el('label', {}, 'Section', which), el('label', {}, 'New kind', kind), el('label', {}, 'Difficulty asked ', shown, difficulty), make);
  panel.append(details); fill();
}
async function regenerateSection(section, kind, difficulty) {
  if (sectionBusy) return;
  sectionBusy = true; updateInspector();
  const target = level, sent = JSON.stringify(level), seed = 1 + Math.floor(Math.random() * 1e9);
  try {
    const ended = await sectionMaker.start({ level, section, kind, difficulty, seed }, () => {});
    if (!ended || level !== target) return;
    if (ended.error) throw new Error(ended.error);
    if (JSON.stringify(level) !== sent) throw new Error('The level changed meanwhile, so the new section was not used. Try again.');
    clearCheck(); if (route) await closeRoute();
    selected = null; sectionPick = section;
    replaceLevel(history, level, ended.events.find(event => event.type === 'section').level, `Regenerate section ${section + 1}`);
    syncTracker(); rebuildScene(); markDirty({ track: false });
    notify(`Section ${section + 1} is new (seed ${seed}). Regenerate again for another, or undo.`);
  } catch (error) { notify(error.message, true, 9000); }
  finally { sectionBusy = false; updateInspector(); }
}

function environmentTools(panel) {
  const section = title => {
    const details=document.createElement('details'); details.className='json-panel';
    details.dataset.tool=title;details.open=inspectorOpen.has(title);
    const summary=document.createElement('summary'); summary.textContent=title;
    details.append(summary); panel.append(details); return details;
  };
  const action = (panel,title,fn) => {
    const button=document.createElement('button'); button.textContent=title;
    button.addEventListener('click',()=>{try {fn(); markDirty(); rebuildScene();} catch(error) {notify(error.message,true);}});
    panel.append(button);
  };
  const field = (panel,title,value,fn) => panel.append(makeField(title,value,next=>{
    try {fn(next);markDirty();rebuildScene();} catch(error) {notify(error.message,true);updateInspector();}
  }));
  const water=section('Water surfaces');
  for (const [index,body] of (level.water||[]).entries()) {
    const heading=document.createElement('h3'); heading.textContent=body.id;water.append(heading);
    try {
      const box=waterBox(body);
      field(water,`${body.id} · surface center`,box.center,next=>moveWater(body,next,box.size));
      field(water,`${body.id} · width`,box.size[0],next=>moveWater(body,box.center,[next,box.size[1],box.size[2]]));
      field(water,`${body.id} · length`,box.size[2],next=>moveWater(body,box.center,[box.size[0],box.size[1],next]));
      field(water,`${body.id} · depth`,body.depth??40,next=>{if(next<=0)throw new Error('Depth must be positive');body.depth=next;});
      field(water,`${body.id} · variants`,(body.variants||[]).join(', '),next=>{body.variants=next.split(',').map(s=>s.trim()).filter(Boolean);});
    } catch(error) {const text=document.createElement('p');text.textContent=error.message;water.append(text);}
    action(water,`Remove water ${body.id}`,()=>level.water.splice(index,1));
  }
  action(water,'Add water at view center',()=>{level.water||=[];level.water.push(waterRectangle(`water_${Date.now().toString(36)}`,controls.target.toArray()));});
  const clones=section('Replay clones');
  const note=document.createElement('p');note.textContent='Clones follow the player after a delay. Preview them with Play.';clones.append(note);
  for (const [index,clone] of (level.clones||[]).entries()) {
    field(clones,`${clone.id} · delay seconds`,clone.delay_seconds??2,next=>{if(next<=0)throw new Error('Delay must be positive');clone.delay_seconds=next;});
    field(clones,`${clone.id} · radius`,clone.radius??.5,next=>{if(next<=0)throw new Error('Radius must be positive');clone.radius=next;});
    field(clones,`${clone.id} · effect (damage/kill)`,clone.kind??'damage',next=>{if(!['damage','kill'].includes(next))throw new Error('Use damage or kill');clone.kind=next;});
    field(clones,`${clone.id} · variants`,(clone.variants||[]).join(', '),next=>{clone.variants=next.split(',').map(s=>s.trim()).filter(Boolean);});
    action(clones,`Remove clone ${clone.id}`,()=>level.clones.splice(index,1));
  }
  action(clones,'Add replay clone',()=>{level.clones||=[];level.clones.push({id:`clone_${Date.now().toString(36)}`,delay_seconds:2,radius:.5,kind:'damage',variants:[]});});
  const rewards=section('Reward settings');
  const target=currentVariant()||level;
  const help=document.createElement('p');help.textContent=target===level?'Editing level reward defaults.':'Editing this variant’s reward overrides. Missing fields inherit level defaults.';rewards.append(help);
  const rewardField=(label,value,fn)=>field(rewards,label,value,next=>{const edited=structuredClone(target.reward||{});fn(edited,next);target.reward=edited;});
  rewardField('Waypoint multiplier',target.reward?.waypoint_scale??level.reward?.waypoint_scale??1,(r,v)=>{r.waypoint_scale=v;});
  rewardField('Idle limit · actions (0 disables)',target.reward?.idle_steps??level.reward?.idle_steps??0,(r,v)=>{if(v<0||!Number.isInteger(v))throw new Error('Idle limit must be a nonnegative integer');r.idle_steps=v;});
  const goal=target.reward?.goal_progress||level.reward?.goal_progress;
  if (goal) {
    rewardField('Goal progress · weight',goal.weight??.01,(r,v)=>{r.goal_progress={...goal,weight:v};});
    rewardField('Goal progress · clamp',goal.clamp??2,(r,v)=>{if(v<=0)throw new Error('Clamp must be positive');r.goal_progress={...goal,clamp:v};});
    rewardField('Goal progress · mode (best/delta)',goal.mode??'delta',(r,v)=>{if(!['best','delta'].includes(v))throw new Error('Use best or delta');r.goal_progress={...goal,mode:v};});
  } else action(rewards,'Add goal progress reward',()=>{target.reward||={};target.reward.goal_progress={weight:.01,clamp:2,mode:'best'};});
  const novelty=target.reward?.novelty||level.reward?.novelty;
  if (novelty) {
    for(const [key,title,fallback] of [['cell','Novelty · cell meters',2],['bonus','Novelty · bonus',.02],['budget','Novelty · episode budget (0 unlimited)',0],['revisit_decay','Novelty · revisit decay',0]])
      rewardField(title,novelty[key]??fallback,(r,v)=>{if(key==='cell'&&v<=0||key==='budget'&&v<0||key==='revisit_decay'&&(v<0||v>1))throw new Error('Value outside allowed range');r.novelty={...novelty,[key]:v};});
  } else action(rewards,'Add novelty reward',()=>{target.reward||={};target.reward.novelty={cell:2,bonus:.02,budget:1,revisit_decay:0};});
}

let actorCatalog = {};

function actorInspector(panel, object) {
  const spec = object.galaxy_ai || object.actor_ai;
  const label = document.createElement('label');
  label.className = 'field';
  const select = document.createElement('select');
  select.setAttribute('aria-label', 'Enemy behavior');
  select.append(new Option('Level patrol', ''));
  for (const key of Object.keys(actorCatalog).sort()) {
    select.append(new Option(key.replaceAll('_', ' '), key));
  }
  select.value = spec?.behavior || '';
  select.addEventListener('change', () => {
    delete object.actor_ai;
    if (select.value) object.galaxy_ai = {...actorCatalog[select.value]};
    else delete object.galaxy_ai;
    markDirty();
    rebuildScene();
  });
  const title = document.createElement('span');
  title.textContent = 'Enemy behavior';
  label.append(title, select);
  panel.append(label);
  if (!spec) return;
  const checkbox = document.createElement('input');
  checkbox.type = 'checkbox';
  checkbox.checked = spec.stompable ?? true;
  checkbox.addEventListener('change', () => { spec.stompable = checkbox.checked; markDirty(); });
  const stomp = document.createElement('label');
  stomp.className = 'field';
  stomp.append('Stompable', checkbox);
  panel.append(stomp);
  for (const [key, caption] of [['speed','Speed · m/s'], ['detect_radius','Sight · m'], ['patrol_radius','Patrol · m'], ['turn_rate','Turn · rad/s']]) {
    panel.append(makeField(caption, spec[key] ?? actorCatalog[spec.behavior]?.[key] ?? 0, value => {
      if (value < 0 || (key === 'detect_radius' && !value)) {
        notify('Check the range of the actor parameter.', true);
        updateInspector();
        return;
      }
      spec[key] = value;
      markDirty();
    }));
  }
  const status = document.createElement('p');
  status.className = 'empty';
  status.id = 'actor-status';
  status.textContent = 'Play to inspect this actor.';
  panel.append(status);
}

function updateInspector() {
  const panel = $('inspector-content');
  for(const details of panel.querySelectorAll('details[data-tool]')) {
    if(details.open)inspectorOpen.add(details.dataset.tool);else inspectorOpen.delete(details.dataset.tool);
  }
  panel.replaceChildren();
  const object = selectedObject();
  $('selected-type').textContent = selected ? labels[selected.group] : 'LEVEL';
  $('duplicate-button').disabled = !object;
  $('delete-button').disabled = !object;
  if (!level) return;
  if (sim) { const note = document.createElement('p'); note.className = 'live-note'; note.textContent = playback.paused ? 'Paused · edits apply live. Press Step or Resume to continue.' : 'Live edit · changes rebuild the simulation and keep the character where it is.'; panel.append(note); }
  const heading = document.createElement('h2'); heading.textContent = object?.id || level.name; panel.append(heading);
  sectionTools(panel);
  if (level.meshes?.length && (!object || selected.group === 'meshes')) {
    const button = document.createElement('button'); button.textContent = '◇ Inspect mesh interior'; button.classList.toggle('active', meshXray); button.style.marginBottom = '20px';
    button.addEventListener('click', () => { meshXray = !meshXray; rebuildScene(); }); panel.append(button);
  }
  if (!object) {
    const tag = document.createElement('span'); tag.className = 'tag'; tag.textContent = level.physics_profile || '3D SIMULATION'; panel.append(tag);
    const stats = document.createElement('div'); stats.className = 'stats';
    for (const [label, count] of [['Geometry', (level.platforms?.length || 0) + (level.meshes?.length || 0)], ['Coins', level.collectibles?.filter(o => !isStar(o)).length || 0], ['Stars', level.collectibles?.filter(isStar).length || 0], ['Enemies', level.enemies?.length || 0]]) {
      const stat = document.createElement('div'); stat.className = 'stat';
      const number = document.createElement('strong'); number.textContent = count;
      const text = document.createElement('span'); text.textContent = label;
      stat.append(number, text); stats.append(stat);
    }
    panel.append(stats);
    for (const [key, title] of [['name', 'Level name'], ['id', 'Identifier']]) panel.append(makeField(title, level[key], next => { level[key] = next; markDirty(); updateTitles(); }));
    panel.append(makeField('Start · position', level.spawn?.position || [0, 1, 0], next => { level.spawn ||= {}; level.spawn.position = next; markDirty(); rebuildScene(); }));
    const current = currentVariant();
    if (current) {
      const wrap = document.createElement('label'); wrap.className = 'field';
      const title = document.createElement('span'); title.textContent = 'Variant start · waypoint';
      const select = document.createElement('select');
      const empty = document.createElement('option'); empty.value = ''; empty.textContent = 'None (use level start)'; select.append(empty);
      const available = (level.waypoints || []).filter(object => object.spawn && isActive(object));
      for (const waypoint of available) {
        const option = document.createElement('option'); option.value = waypoint.id; option.textContent = waypoint.id; select.append(option);
      }
      if (current.spawn_waypoint && !available.some(object => object.id === current.spawn_waypoint)) {
        const option = document.createElement('option'); option.value = current.spawn_waypoint; option.textContent = `${current.spawn_waypoint} (unavailable)`; option.disabled = true; select.append(option);
      }
      select.value = current.spawn_waypoint || '';
      const hasExplicitSpawn = current.spawn !== undefined;
      select.disabled = hasExplicitSpawn;
      select.addEventListener('change', () => {
        if (select.value) current.spawn_waypoint = select.value;
        else delete current.spawn_waypoint;
        markDirty(); rebuildScene();
      });
      wrap.append(title, select); panel.append(wrap);
      if (hasExplicitSpawn) {
        const warning = document.createElement('p'); warning.className = 'warning'; warning.textContent = 'This variant defines an explicit spawn. The core rejects combining spawn and spawn_waypoint; to choose a waypoint, remove spawn from this variant in the level JSON. No data was deleted.'; panel.append(warning);
      }
    }
    const characterRow = document.createElement('label'); characterRow.className = 'field'; characterRow.textContent = 'Character';
    const characterSelect = document.createElement('select');
    for (const ch of characterChoices(level.physics_profile)) { const option = document.createElement('option'); option.value = ch; option.textContent = ch[0].toUpperCase()+ch.slice(1); characterSelect.append(option); }
    characterSelect.value = currentVariant()?.character || level.character || 'mario';
    characterSelect.addEventListener('change', () => { const v = currentVariant(); if (v) v.character = characterSelect.value; else level.character = characterSelect.value; markDirty(); });
    characterRow.append(characterSelect); panel.append(characterRow);
    const help = document.createElement('p'); help.className = 'empty'; help.textContent = 'Select an object in the scene or in the list to edit position, rotation and properties. The JSON keeps every level field.'; panel.append(help);
    environmentTools(panel);
    for (const key of ['reward', 'water', 'clones', 'fludd', 'cloud', 'yoshi', 'player_physics', 'powerups']) {
      const details = document.createElement('details'); details.className = 'json-panel';
      const title = document.createElement('summary'); title.textContent = `${key} JSON`;
      const input = document.createElement('textarea'); input.spellcheck = false; input.value = JSON.stringify(level[key] ?? null, null, 2);
      const apply = document.createElement('button'); apply.textContent = 'Apply';
      apply.addEventListener('click', () => {
        try {
          const value = JSON.parse(input.value);
          if (value !== null && (['water', 'clones'].includes(key) ? !Array.isArray(value) : typeof value !== 'object' || Array.isArray(value))) throw new Error('Invalid field shape');
          if (value === null) delete level[key]; else level[key] = value;
          markDirty(); rebuildScene();
        } catch (error) { notify(error.message, true); }
      });
      details.append(title, input, apply); panel.append(details);
    }
  } else {
    {
      const tools = document.createElement('div'); tools.className = 'transform-tools';
      for (const [mode, title] of [['translate', '↔ Move · W'], ['rotate', '↻ Rotate · E'], ['scale', '⤢ Scale · R']]) {
        if (mode === 'rotate' && !ROTATABLE.includes(selected.group)) continue;
        if (mode === 'scale' && !SCALABLE.includes(selected.group)) continue;
        const button = document.createElement('button'); button.textContent = title;
        button.classList.toggle('active', transformMode === mode);
        button.addEventListener('click', () => setTransformMode(transformMode === mode ? null : mode)); tools.append(button);
      }
      panel.append(tools);
    }
    const change = (key, next) => { object[key] = next; markDirty(); rebuildScene(); };
    panel.append(makeField('Identifier', object.id, next => change('id', next)));
    if (object.kind) panel.append(makeField('Type', object.kind, next => change('kind', next)));
    if (selected.group === 'enemies' && ['goomba','boss','bobomb','thwomp'].includes(object.kind) && Object.keys(actorCatalog).length) actorInspector(panel, object);
    if (object.shape) panel.append(makeField('Geometry', object.shape, next => change('shape', next)));
    const positionKey = selected.group === 'gravity_fields' ? 'center' : 'position';
    if (['platforms', 'meshes'].includes(selected.group) && compilePath(object.motion)) panel.append(makeField('Rail offset · meters', object.motion.path_offset || [0, 0, 0], next => { object.motion.path_offset = next; markDirty(); rebuildScene(); }));
    else panel.append(makeField(selected.group === 'gravity_fields' ? 'Attraction center · meters' : 'Position · meters', object[positionKey] || [0, 0, 0], next => change(positionKey, next)));
    if (selected.group === 'meshes') {
      const info = document.createElement('p'); info.className = 'empty'; info.textContent = `${object.vertices?.length || 0} vertices · ${object.triangles?.length || 0} triangles. Model local collision geometry below.`; panel.append(info);
      meshTools(panel,object);
    }
    if (selected.group === 'gravity_roads') {
      panel.append(makeField('Travel direction', object.axis || [0,1,0], next => change('axis', next)));
      panel.append(makeField('Beam length · meters', object.length || 25, next => change('length', Math.max(.01,next))));
    }
    if (object.size) panel.append(makeField('Size · meters', object.size, next => change('size', next)));
    if (['platforms', 'meshes', 'hazards', 'gravity_fields'].includes(selected.group) || object.rotation) panel.append(makeField('XYZ rotation · radians', object.rotation || [0, 0, 0], next => change('rotation', next), { step: '.05' }));
    if (selected.group === 'waypoints' || object.radius !== undefined) panel.append(makeField('Radius · meters', object.radius ?? 1, next => change('radius', Math.max(.01, next))));
    if (selected.group === 'waypoints') {
      panel.append(makeField('Reward', object.reward ?? 0, next => change('reward', next)));
      panel.append(makeField('Yaw · radians', object.yaw ?? 0, next => change('yaw', next)));
      for (const [key, title] of [['ordered', 'Insert in the route sequence'], ['spawn', 'Can be used as the variant start'], ['respawn', 'Update checkpoint when reached']]) {
        const field = document.createElement('label'); field.className = 'field-check';
        const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.checked = Boolean(object[key]);
        checkbox.addEventListener('change', () => change(key, checkbox.checked));
        field.append(checkbox, document.createTextNode(title)); panel.append(field);
      }
    }
    if (selected.group === 'collectibles') {
      const rule = object.spawn;
      const info = document.createElement('p'); info.className = 'empty';
      info.textContent = rule ? `Dormant until: ${rule.trigger}${rule.source ? ` “${rule.source}”` : ''} · appears at ${rule.at || 'authored'}${rule.lifetime_steps ? ` · lasts ${rule.lifetime_steps} steps` : ''}. Edit \`spawn\` in the JSON below.` : 'No spawn rule: it exists from the start. Add `spawn` in the JSON below to make it dormant (switch, box or requirements).';
      panel.append(info);
    }
    if (object.material) panel.append(makeField('Material', object.material, next => change('material', next)));
    if (object.value !== undefined) panel.append(makeField('Value', object.value, next => change('value', next)));
    if (object.strength !== undefined) panel.append(makeField('Gravity strength', object.strength, next => change('strength', next)));
    if (object.vector) panel.append(makeField('Gravity vector', object.vector, next => change('vector', next)));
    if (object.surface_velocity) panel.append(makeField('Surface velocity · m/s', object.surface_velocity, next => change('surface_velocity', next)));
    if (selected.group === 'gravity_fields') {
      panel.append(makeField('Region shape', object.region_shape || 'sphere', next => change('region_shape', next)));
      panel.append(makeField('Region center · meters', object.region_center || object.center || [0, 0, 0], next => change('region_center', next)));
      panel.append(makeField('Region half extents · meters', object.half_extents || [1, 1, 1], next => change('half_extents', next)));
      panel.append(makeField('Priority', object.priority || 0, next => change('priority', next)));
      if (object.kind === 'segment') panel.append(makeField('Segment end · meters', object.end || object.center || [0, 0, 0], next => change('end', next)));
      const inverse = document.createElement('label'); inverse.className = 'field-check';
      const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.checked = Boolean(object.inverse); checkbox.addEventListener('change', () => change('inverse', checkbox.checked));
      inverse.append(checkbox, document.createTextNode('Invert gravity direction')); panel.append(inverse);
    }
    if (object.speed !== undefined) panel.append(makeField('Speed', object.speed, next => change('speed', next)));
    if (object.health !== undefined) panel.append(makeField('Health', object.health, next => change('health', next)));
    if (object.motion) {
      const subheading = document.createElement('h2'); subheading.textContent = 'Movimento'; subheading.style.marginTop = '22px'; panel.append(subheading);
      for (const [key, title] of [['kind', 'Type'], ['axis', 'Axis'], ['speed', 'Speed · rad/s'], ['amplitude', 'Amplitude · m'], ['phase', 'Phase · rad']]) {
        if (object.motion[key] !== undefined) panel.append(makeField(title, object.motion[key], next => { object.motion[key] = next; markDirty(); rebuildScene(); }));
      }
    }
    panel.append(makeField('Variants · comma-separated IDs', object.variants?.join(', ') || '', next => { object.variants = next.split(',').map(s => s.trim()).filter(Boolean); markDirty(); rebuildScene(); }));
  }
  refreshJsonEditor();
}

function refreshJsonEditor() {
  // Large imported collision maps should not stringify a second full copy just
  // because the inspector changes selection while its JSON disclosure is shut.
  $('object-json').value = $('json-details').open && level ? JSON.stringify(selectedObject() || level, null, 2) : '';
}

function updateTitles() {
  $('level-title').textContent = level.name || level.id || 'Untitled level';
  $('level-description').textContent = level.description || '';
  const provenance = level.provenance;
  $('provenance-note').textContent = typeof provenance === 'string' ? provenance : provenance?.notice || provenance?.note || provenance?.description || 'Approximate authored geometry. The files include editable entities and mechanics; they are not an extraction of the original maps.';
}

async function loadLevel(file) {
  const token = ++loadToken;
  if (sim) await stopSimulation();
  const document = await api(`/api/levels/${encodeURIComponent(file)}`);
  if (token !== loadToken) return;
  level = document;
  filename = file;
  $('level-select').value = file;
  useLevel();
}

function updateVariantOptions() {
  if (!level.variants?.some(v => v.id === variant)) variant = level.default_variant || level.variants?.[0]?.id || '';
  $('variant-select').replaceChildren();
  for (const v of level.variants?.length ? level.variants : [{ id: '', name: 'Default' }]) {
    const option = document.createElement('option'); option.value = v.id; option.textContent = v.name || v.id; $('variant-select').append(option);
  }
  $('variant-select').value = variant;
}
function useLevel() {
  clearCheck();
  dirty = false; elapsed = 0; selected = null;
  $('coordinates').textContent = 'Y ↑';
  $('save-button').textContent = 'Save level';
  variant = level.default_variant || level.variants?.[0]?.id || '';
  updateVariantOptions();
  history.clear();
  look.setTheme(themeId, level);
  updateTitles(); rebuildScene(false); frameAll(); syncTracker(); updateModeUI();
  notify('Level loaded. Select an object to edit.');
}

function frameAll() {
  if (!level) return;
  const box = new THREE.Box3();
  for (const item of renderObjects) if (item.node.visible && item.group !== 'gravity_fields' && item.group !== 'hazards' && !isAuxiliary(item.group, item.object)) {
    box.expandByObject(item.node);
    if (item.pathData) for (const point of item.pathData.points) box.expandByPoint(point.clone().add(item.pathData.offset));
  }
  if (box.isEmpty()) box.setFromCenterAndSize(new THREE.Vector3(), new THREE.Vector3(20, 20, 20));
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const halfFov = Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * Math.min(camera.aspect, 1));
  const distance = Math.max(12, size.length() * .55 / Math.sin(halfFov));
  camera.far = Math.max(2000, distance * 6 + size.length() * 2);
  camera.near = Math.max(.02, Math.min(.2, distance / 5000));
  camera.updateProjectionMatrix();
  controls.maxDistance = camera.far * .7;
  if (scene.fog) scene.fog.density = .7 / Math.max(size.length() * 4, 1000);
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(.9, .65, 1).normalize().multiplyScalar(distance));
  controls.update();
  grid.position.y = Math.min(-.02, box.min.y - .06);
  look.fitShadows(box);
}

function focusSelection() {
  const item = renderObjects.find(o => selected?.group === o.group && selected?.index === o.index);
  if (!item) return;
  const box = new THREE.Box3().setFromObject(item.node);
  const center = box.getCenter(new THREE.Vector3());
  const distance = Math.max(4, box.getSize(new THREE.Vector3()).length() * 1.6);
  const direction = camera.position.clone().sub(controls.target).normalize();
  controls.target.copy(center); camera.position.copy(center).addScaledVector(direction, distance); controls.update();
}

function animateObjects(time) {
  for (const node of world.children) {
    const water = node.userData.waterBody;
    if (water?.level_signal) node.position.y = sim?.active_signals?.includes(water.level_signal) ? (water.level_offset || 0) : 0;
  }
  world.children.filter(node => node.userData.spawn).forEach(node => { node.visible = !sim; });
  const scaled = time * (currentVariant()?.time_scale ?? 1);
  const collected = new Set(sim?.collected || []), defeated = new Set(sim?.defeated || []), visited = new Set(sim?.waypoints || []);
  const spent = new Set([...(sim?.activated_switches || []), ...(sim?.broken_breakables || [])]);
  for (const item of renderObjects) {
    const { node, object, group, basePosition, baseQuaternion } = item;
    node.position.copy(basePosition); node.quaternion.copy(baseQuaternion);
    node.visible = isVisibleEntry(group, object) && !collected.has(object.id) && !defeated.has(object.id) && !(group === 'waypoints' && visited.has(object.id)) && !(spent.has(object.id)) && !(group === 'collectibles' && !collectibleVisible(object.id, sim));
    if (sim && group === 'meshes' && object.surfaces?.length && object.surfaces.every(label => label.split('_').includes('BULB'))) node.visible &&= sim.avatar?.power === 'bulb';
    if (sim && group === 'hazards' && ['fire_bar', 'flame_jet', 'electric_rail', 'lava_prominence'].includes(object.kind)) node.visible = false;
    if (group === 'gravity_roads' && (sim?.disabled_gravity_roads || []).includes(object.id)) node.visible = false;
    if (group === 'collectibles' && sim?.collectible_positions?.[object.id]) node.position.copy(vec(sim.collectible_positions[object.id]));
    if (dragging !== item) node.scale.setScalar(group === 'waypoints' && sim?.next_waypoint === object.id ? 1.12 + Math.sin(time * 6) * .06 : 1);
    const editing = transformMode && selected?.group === group && selected?.index === item.index && (!sim || dragging === item);
    const pose = ['platforms', 'meshes'].includes(group) ? sim?.mesh_poses?.[object.id] : null;
    if (group === 'meshes' && sim) {
      // Simulation state wins: triggered, tilting and falling meshes are posed by the simulator.
      const signals = new Set(sim.active_signals || []);
      if ((sim.collapsed_meshes || []).includes(object.id) || (sim.hidden_meshes || []).includes(object.id) || (object.require_signal && !signals.has(object.require_signal)) || (object.block_signal && signals.has(object.block_signal))) node.visible = false;
      if (dragging !== item) node.scale.set(...(pose?.scale ?? [1, 1, 1]));
      if (pose && !editing) { node.position.copy(vec(pose.position)); node.quaternion.set(...pose.rotation); }
    }
    if (group === 'platforms' && pose && !editing) { node.position.copy(vec(pose.position)); node.quaternion.set(...pose.rotation); }
    if (object.motion && !editing && !pose && ['platforms', 'meshes'].includes(group)) {
      const motion = object.motion;
      if (item.pathData) node.position.copy(samplePath(item.pathData, scaled));
      const axis = vec(motion.axis || [0, 1, 0]).normalize();
      const phase = (motion.speed || 0) * scaled + (motion.phase || 0);
      if (motion.kind === 'rotate' || motion.kind === 'swing') node.quaternion.copy(new THREE.Quaternion().setFromAxisAngle(axis, motion.kind === 'swing' ? Math.sin(phase) * (motion.amplitude || 0) : phase)).multiply(baseQuaternion);
      else if (motion.kind === 'ping_pong') node.position.addScaledVector(axis, Math.sin(phase) * (motion.amplitude || 0));
    }
    if (group === 'gravity_fields' && node.visible) updateGravityVisual(node, object);
    if (group === 'gravity_roads' && node.visible) {
      node.traverse(ch => { if (ch.userData.beamPulse !== undefined) ch.material.opacity = ch.userData.beamPulse * (0.82 + 0.18 * Math.sin(time * 3.2)); });
    }
    if (group === 'hazards' && node.visible && !sim) {
      for (const part of node.children) {
        if (part.userData.fireBarSpin) part.rotation.y = part.userData.fireBarSpin.phase + part.userData.fireBarSpin.speed * scaled;
        if (part.userData.jetCycle) {
          const jc = part.userData.jetCycle, total = Math.max(.2, jc.grow + jc.full + jc.shrink + jc.rest);
          const t = scaled % total;
          const k = t < jc.grow ? t / Math.max(.01, jc.grow) : t < jc.grow + jc.full ? 1 : t < jc.grow + jc.full + jc.shrink ? 1 - (t - jc.grow - jc.full) / Math.max(.01, jc.shrink) : .04;
          part.scale.set(1, Math.max(.04, k), 1);
        }
        if (part.userData.prominencePath && part.userData.prominencePath.pts.length > 1) {
          const pts = part.userData.prominencePath.pts;
          const u = ((scaled * 0.18) % 1) * (pts.length - 1);
          const i0 = Math.floor(u), i1 = Math.min(pts.length - 1, i0 + 1);
          part.position.lerpVectors(pts[i0], pts[i1], u - i0);
        }
      }
    }
    const motionStyle = resolveStyle(styleId).animations;
    if (group === 'collectibles' && !editing && motionStyle !== 'none') node.rotateY(time * 1.7);
    if (motionStyle === 'full' && !editing) {
      const seed = item.index * 1.7;
      if (group === 'collectibles') node.position.y += Math.sin(time * 2.4 + seed) * .09;
      else if (group === 'enemies') { node.scale.y *= 1 + Math.sin(time * 5 + seed) * .05; node.scale.x *= 1 - Math.sin(time * 5 + seed) * .025; node.scale.z = node.scale.x; }
      else if (group === 'switches' || group === 'waypoints') node.scale.multiplyScalar(1 + Math.sin(time * 3 + seed) * .04);
    }
    if (group === 'enemies' && !editing) {
      const ai = sim?.enemy_ai?.[object.id];
      if ((sim?.enemy_positions && !sim.enemy_positions[object.id]) || ai?.mode === 'hidden') node.visible = false;
      if (ai && dragging !== item) {
        if (ai.mode === 'shell' || ai.mode === 'sliding') node.scale.y *= .52;
        if (ai.mode === 'stunned') node.rotation.z += Math.PI * .5;
        if (ai.mode === 'windup') node.scale.y *= .84 + Math.cos(ai.timer * 27) * .06;
        if (ai.mode === 'charge' || ai.mode === 'lunge') { node.rotation.x += .22; node.scale.z *= 1.12; }
        if (ai.mode === 'drop') node.scale.y *= 1.14;
        if (ai.mode === 'watch' && (ai.behavior === 'ghost' || ai.behavior === 'big_boo')) node.scale.setScalar(.86);
        if (ai.mode === 'flee') node.rotation.z += Math.sin(ai.timer * 22) * .16;
        if (ai.mode === 'recover' && ai.behavior === 'whomp') node.rotation.x += Math.PI * .5;
        const [vx,,vz] = ai.velocity;
        if (Math.hypot(vx,vz) > .05) node.rotation.y = Math.atan2(vx,vz);
      }
      const walking = ai ? Math.hypot(...ai.velocity) > .05 : object.speed;
      for (const part of node.children) {
        if (part.userData.flap) part.rotation.z = motionStyle === 'none' ? 0 : Math.sin(scaled * 11 + item.index) * part.userData.flap * .55;
        if (part.userData.stride) {
          const swing = motionStyle !== 'none' && walking ? Math.sin(scaled * 9 + item.index) * part.userData.stride : 0;
          part.rotation.x = swing * .5;
          part.position.z = (object.radius || .45) * (.21 + .22 * swing);
        }
      }
    }
    if (group === 'enemies' && !editing && sim?.enemy_positions?.[object.id]) {
      node.position.copy(vec(sim.enemy_positions[object.id]));
    } else if (group === 'enemies' && object.kind === 'thwomp' && !editing) node.position.y += Math.max(0, Math.sin(scaled * (object.speed || 0))) * 3;
    else if (group === 'enemies' && object.patrol?.length > 1 && object.speed && !editing) {
      const points = object.patrol.map(p => vec(p));
      const total = points.slice(1).reduce((sum, p, i) => sum + p.distanceTo(points[i]), 0);
      if (total > 0) {
        let distance = ((scaled * object.speed) % (total * 2) + total * 2) % (total * 2);
        if (distance > total) distance = total * 2 - distance;
        for (let i = 1; i < points.length; i++) {
          const length = points[i].distanceTo(points[i - 1]);
          if (distance <= length && length > 0) { node.position.copy(points[i - 1]).lerp(points[i], distance / length); break; }
          distance -= length;
        }
      }
    }
  }
  refreshSelection();
}

function addObject() {
  if (!level) return;
  const kind = $('add-kind').value;
  if (kind === 'yoshi_egg') level.yoshi ||= {flutter_seconds: .8, flutter_speed: 4};
  const group = kind.startsWith('mesh_') ? 'meshes' : [...Object.values(powerupItems).flat(), 'coin', 'red_coin', 'purple_coin', 'blue_coin', 'star', 'cloud_flower', 'yoshi_egg', 'finish', 'nozzle_hover', 'nozzle_rocket', 'nozzle_turbo'].includes(kind) ? 'collectibles' : kind;
  const id = `${kind}_${Date.now().toString(36)}`;
  const position = controls.target.toArray().map(n => Math.round(n * 10) / 10);
  let object;
  if (group === 'platforms') object = { id, shape: 'box', position, size: [4, .5, 4], rotation: [0, 0, 0], material: 'stone' };
  else if (group === 'meshes') object = meshPrimitive(kind==='mesh_box'?'box':'plane',id,position);
  else if (group === 'collectibles') object = { id, kind, position, radius: kind === 'star' ? .5 : .25, value: kind === 'red_coin' ? 2 : 1 };
  else if (group === 'launchers') object = { id, position, radius: 1.5, path: [position, [position[0], position[1] + 8, position[2] + 10]], flight_seconds: 2, charge_seconds: .25, variants: [] };
  else if (group === 'gravity_roads') object = { id, position, axis:[0,1,0], length:25, radius:2.5, unit_scale:.01, variants:[] };
  else if (group === 'refills') object = { id, position, radius: .75 };
  else if (group === 'enemies') object = { id, kind: 'goomba', position, radius: .45, health: 1, patrol: [position, [position[0] + 3, position[1], position[2]]], speed: 1 };
  else if (group === 'hazards') object = { id, kind: 'lava', position, size: [4, .2, 4], rotation: [0, 0, 0] };
  else if (group === 'switches') object = { id, kind: 'ground_pound', position, radius: .45, variants: [] };
  else if (group === 'breakables') object = { id, kind: 'box', position, size: [.8, .6, .8], variants: [] };
  else if (group === 'waypoints') object = { id, position, radius: 1, reward: .1, yaw: 0, spawn: false, respawn: false, ordered: true, variants: [] };
  else object = { id, kind: 'point', center: position, strength: 25, radius: 10, priority: 0 };
  level[group] ||= []; level[group].push(object);
  selected = { group, index: level[group].length - 1 };
  recordStructural({ type: 'insert', group, index: selected.index, object: structuredClone(object) });
  markDirty({ track: false }); rebuildScene(); notify(`${id} added.`);
}

async function save() {
  if (!level) return;
  const name = filename || `${level.id || 'new_level'}.json`;
  await api(`/api/levels/${encodeURIComponent(name)}`, { method: 'PUT', body: JSON.stringify(level) });
  filename = name; dirty = false; $('save-button').textContent = 'Save level'; notify(`Saved to levels/${name}`);
  if (![...$('level-select').options].some(option => option.value === name)) {
    const option = document.createElement('option'); option.value = name; option.textContent = level.name || name; $('level-select').append(option);
  }
  $('level-select').value = name;
}

function exportLevel() {
  if (!level) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(level, null, 2) + '\n'], { type: 'application/json' }));
  const link = document.createElement('a'); link.href = url; link.download = filename || `${level.id || 'level'}.json`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function updateSimulationView() {
  if (!sim) return;
  const style = resolveStyle(styleId);
  const status = $('actor-status');
  if (status && selected?.group === 'enemies') {
    const ai = sim.enemy_ai?.[level.enemies[selected.index]?.id];
    status.textContent = ai ? `${ai.mode} · ${ai.timer.toFixed(2)} s · HP ${ai.health} · ${Math.hypot(...ai.velocity).toFixed(2)} m/s` : 'Inactive';
  }
  effects.visible = style.effects;
  for (const node of effectPool.values()) node.visible = false;
  if (style.effects) for (const effect of runtimeEffects(level, sim)) {
    if (effect.kind === 'yoshi' && style.avatar === 'full') continue;
    let node = effectPool.get(effect.id);
    if (!node) { node = new THREE.Mesh(effectGeometry[effect.kind], effectMaterials[effect.kind]); effectPool.set(effect.id, node); effects.add(node); }
    node.visible = true;
    if (effect.kind === 'jet' || effect.kind === 'water') {
      const start = vec(effect.start), end = vec(effect.end), direction = end.clone().sub(start);
      node.position.copy(start).add(end).multiplyScalar(.5);
      node.scale.set(effect.radius, Math.max(.001, direction.length()), effect.radius);
      node.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction.lengthSq() ? direction.normalize() : new THREE.Vector3(0, 1, 0));
    } else {
      node.position.copy(vec(effect.position));
      if (effect.kind === 'cloud') { node.scale.copy(vec(effect.size)); node.quaternion.set(...effect.rotation); }
      else node.scale.setScalar(effect.radius);
    }
  }
  player.position.copy(vec(sim.position));
  // State positions describe the collision center; the model starts at its feet.
  const up = vec(sim.up || [0, 1, 0]).normalize();
  player.position.addScaledVector(up, sim.avatar?.power === 'mega' ? -1.2 : sim.riding_yoshi ? .02 : -.45);
  if (Array.isArray(sim.facing)) {
    const forward = vec(sim.facing).normalize();
    const right = new THREE.Vector3().crossVectors(up, forward).normalize();
    const correctedForward = new THREE.Vector3().crossVectors(right, up).normalize();
    player.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, up, correctedForward));
  } else {
    player.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up);
    if (typeof sim.facing === 'number') player.rotateY(sim.facing);
  }
  const activeWaypoints = (level?.waypoints || []).filter(isActive);
  const visitedWaypoints = new Set(sim.waypoints || []);
  const visitedCount = activeWaypoints.filter(object => visitedWaypoints.has(object.id)).length;
  const waypointHud = level?.waypoints?.length ? `\n◆ Waypoints ${visitedCount}/${activeWaypoints.length}   Next: ${sim.next_waypoint || '—'}   Checkpoint: ${sim.respawn_waypoint || '—'}   Deaths: ${sim.deaths ?? 0}` : '';
  $('sim-hud').textContent = `${playback.paused ? '⏸ PAUSED · ' : ''}${sim.avatar?.character || level.character || 'mario'} · facing ${facingHeading(sim).toFixed(0)}° · (${(sim.facing || [0,0,1]).map(x => x.toFixed(2)).join(', ')})${avatarStatus(sim) ? ` · ${avatarStatus(sim)}` : ''}\n♥ ${sim.health ?? 8}   ● ${sim.coins ?? 0}${level?.collectibles?.some(c => c.kind === 'purple_coin') ? `   ◈ ${sim.purple_coins ?? 0}` : ''}${level?.collectibles?.some(c => c.kind === 'blue_coin') ? `   ◇ ${sim.blue_coins ?? 0}` : ''}   ★ ${sim.stars ?? 0}   ${(sim.time || 0).toFixed(1)}s${sim.success ? '   LEVEL COMPLETE' : sim.terminated ? '   GAME OVER' : sim.truncated ? '   TIME LIMIT' : ''}${waypointHud}${sim.riding_yoshi ? '\nYoshi · hold jump to flutter · crouch + jump to dismount' : ''}${sim.launcher ? '\nLaunch star flight' : ''}${sim.diving ? ' · Dive' : sim.wall_sliding ? ' · Wall slide' : ''}${sim.cloud_form ? `\n☁ Cloud Mario · ${sim.cloud_charges} clouds left` : ''}${level.fludd && isActive(level.fludd) ? `\nFLUDD ${sim.nozzle || level.fludd.nozzle} · ${Math.round(100 * sim.water / (level.fludd.water_max ?? 100))}% water${sim.in_water ? ' · Swimming' : ''}` : ''}`;
  if (sim.air && (sim.air.underwater || sim.air.fraction < 1)) {
    $('sim-hud').textContent += `\nAir ${Math.round(100 * sim.air.fraction)}% · ${sim.air.underwater ? 'Underwater' : 'Recovering'}`;
  }
  if (cameraMode === 'free') {
    const target = vec(sim.position);
    const delta = target.clone().sub(controls.target);
    controls.target.addScaledVector(delta, .2); camera.position.addScaledVector(delta, .2);
  }
  look.pushTrail(sim.position, overlays.trail);
  $('coordinates').textContent = sim.position?.map((n, i) => `${['X', 'Y', 'Z'][i]} ${n.toFixed(1)}`).join('  ') || 'Y ↑';
}


// ================================================================ simulation control
function readActions() {
  const actions = [Number(keys.has('KeyD')) - Number(keys.has('KeyA')), Number(keys.has('KeyS')) - Number(keys.has('KeyW')), Number(keys.has('Space')), Number(keys.has('ShiftLeft') || keys.has('ShiftRight')), Number(keys.has('KeyE'))];
  if (level.physics_profile === 'sunshine') actions.push(Number(keys.has('KeyQ')), Number(keys.has('KeyX')), Number(keys.has('KeyR')) - Number(keys.has('KeyF')));
  return actions;
}

function updateModeUI() {
  const mode = replaying ? 'replay' : playback.state, active = playback.active;
  document.body.classList.remove('mode-stopped', 'mode-playing', 'mode-paused', 'mode-replay');
  document.body.classList.add(`mode-${mode}`);
  $('play-button').disabled = !level || (simBusy && !active) || playback.playing;
  $('play-button').textContent = playback.paused ? '▶ Resume' : playback.playing ? '▶ Playing' : '▶ Play';
  $('play-button').classList.toggle('active', playback.playing);
  $('pause-button').disabled = !active; $('pause-button').classList.toggle('active', playback.paused);
  $('pause-button').textContent = playback.paused ? '⏸ Paused' : '⏸ Pause';
  $('step-button').disabled = !playback.paused; $('stop-button').disabled = !active;
  $('record-button').disabled = !active || replaying;
  $('keep-check').disabled = active;
  $('mode-badge').textContent = replaying ? 'ROUTE REPLAY' : playback.paused ? 'PAUSED · LIVE EDIT' : playback.playing ? 'PLAYING · LIVE EDIT' : 'SCENE';
  $('hint').textContent = active ? 'WASD move · Space jump · Shift crouch · E ability · edit anything while it runs' : 'Drag to orbit · scroll to zoom · click to select';
  $('apply-now-button').hidden = !(active && (!$('live-check').checked || pendingEdits));
  if (active) $('speed-select').value = String(playback.speed);
}

// Shared by Play and Run-from-route: adopt a freshly started native state as the live session.
function beginSession(state, { paused = false } = {}) {
  sim = state; simPrevious = null; lastStep = 0; episodeReward = 0; replaying = false;
  routePlayer?.pause();
  perf.stepsWindow = 0; perf.windowStart = performance.now();
  recording = null; recordActive = false; $('route-export-button').disabled = true;
  playback.play(); if (paused) playback.pause();
  if (resolveStyle(styleId).id === 'headless') setSpeed('max');
  look.clearEffects(); $('sim-hud').hidden = false;
  applyAvatarStyle(); updateInspector(); updateSimulationView();
  notify(level.physics_profile === 'sunshine' ? 'WASD: move · Space: jump · Shift: crouch · E: spray · Q: dive · X: nozzle · R/F: aim · F6: pause · Esc: stop' : 'WASD: move · Space: jump · Shift: crouch · E: ability / spin / tongue · F6: pause · Esc: stop', false, 10000);
  renderer.domElement.tabIndex = 0; renderer.domElement.focus();
  controls.target.copy(vec(sim.position)); camera.position.copy(vec(sim.position)).add(new THREE.Vector3(10, 8, 12));
  updateRouteUI();
}

async function startSimulation() {
  if (!level || simBusy || playback.active) return;
  simBusy = true;
  $('play-button').disabled = true; $('play-button').textContent = 'Loading…';
  notify('Preparing collision and native simulation…', false, 10000);
  try {
    prePlayLevel = $('keep-check').checked ? null : structuredClone(level);
    const result = await api('/api/sim/start', { method: 'POST', body: JSON.stringify({ level, variant }) });
    beginSession(result.state);
    logLine('sim', `Play · ${level.name || level.id} · variant ${variant || 'Default'}`);
  } catch (error) { prePlayLevel = null; notify(error.message, true, 9000); }
  finally { simBusy = false; updateModeUI(); }
}

async function stopSimulation({ restart = false } = {}) {
  reloader.cancel(); pendingEdits = false;
  const discard = !restart && prePlayLevel;
  playback.stop(); sim = null; simPrevious = null; replaying = false; keys.clear(); routePlayer?.pause();
  footprint.visible = false; cameraSnap = true;
  camera.fov = 48; camera.updateProjectionMatrix();
  player.visible = false; effects.visible = false; look.clearEffects();
  if (recordActive && recording) $('route-export-button').disabled = false;
  recordActive = false;
  controls.enabled = true; camera.up.set(0, 1, 0);
  $('record-button').textContent = '● Record'; $('sim-hud').hidden = true; $('coordinates').textContent = 'Y ↑';
  if (discard) {
    level = prePlayLevel; selected = null; updateVariantOptions(); history.clear();
    logLine('edit', 'Edits made during Play were discarded (Keep edits was off).');
  }
  if (!restart) prePlayLevel = null;
  try { await api('/api/sim/stop', { method: 'POST', body: '{}' }); } catch (_) { /* The server may already be shut down. */ }
  rebuildScene(); syncTracker(); updateModeUI(); updateInspector(); updateRouteUI();
  if (!restart) logLine('sim', 'Stop');
}

async function restartSimulation() {
  if (!playback.active) { await startSimulation(); return; }
  const wasPaused = playback.paused, speed = playback.speed;
  await stopSimulation({ restart: true });
  await startSimulation();
  if (!playback.active) return;
  playback.setSpeed(speed); if (wasPaused) playback.pause();
  updateModeUI();
}

function togglePause() {
  if (!playback.active) return;
  playback.togglePause(); updateModeUI(); updateInspector();
  logLine('sim', playback.paused ? 'Paused — edits still apply live; Step advances one action.' : 'Resumed');
}
function stepOnce() { if (playback.paused) playback.stepOnce(); }
function setSpeed(speed) {
  playback.setSpeed(speed === 'max' ? 'max' : Number(speed));
  $('speed-select').value = String(playback.speed);
}

// ---- live reload: edits during Play rebuild the native environment, keeping progress
function requestReload() {
  if (!sim || replaying) return;
  if (!$('live-check').checked) { pendingEdits = true; updateModeUI(); return; }
  pendingEdits = false; reloader.request();
}
async function reloadSimulation() {
  if (!sim || replaying) return;
  while (simBusy) await new Promise(resolve => setTimeout(resolve, 8));
  if (!sim) return;
  simBusy = true;
  try {
    const result = await api('/api/sim/reload', { method: 'POST', body: JSON.stringify({ level, variant }) });
    if (!sim) return;
    simPrevious = null; sim = result.state; pendingEdits = false;
    reloadInfo = { ok: true, ms: result.milliseconds, adopted: result.adopted };
    logLine('edit', `Live reload ${result.milliseconds} ms · ${result.adopted ? 'character, clock and score kept' : 'restarted from spawn (this native library has no mrl_adopt; rebuild it)'}`);
    updateSimulationView();
  } catch (error) {
    reloadInfo = { ok: false, message: error.message };
    logLine('error', `Edit not applied: ${error.message}. The previous version keeps running.`);
    $('status').textContent = `Edit not applied: ${error.message}`; $('status').classList.add('visible');
  } finally { simBusy = false; updateModeUI(); }
}

const lookContext = {
  positionOf: id => renderObjects.find(item => item.object.id === id)?.node.getWorldPosition(new THREE.Vector3()),
  kindOf: id => renderObjects.find(item => item.object.id === id)?.object.kind || ''
};
function noteSimEvents(previous, next) {
  if (!previous) return;
  if (next.stars > previous.stars) logLine('sim', `★ Star collected (${next.stars})`);
  if (next.deaths > previous.deaths) logLine('sim', `Death #${next.deaths}`);
  if (!previous.success && next.success) logLine('sim', `LEVEL COMPLETE in ${next.time.toFixed(2)} s · reward ${episodeReward.toFixed(2)}`);
  if (!previous.terminated && next.terminated) logLine('sim', 'Game over');
  if (!previous.truncated && next.truncated) logLine('sim', 'Time limit reached');
}

async function pumpSimulation(now) {
  if (!sim || simBusy || replaying || !playback.active) return;
  if (sim.terminated || sim.truncated) {
    if ($('auto-check').checked && now - lastStep > 400) { lastStep = now; episodeCount += 1; restartSimulation(); }
    return;
  }
  const due = playback.stepsDue(now);
  if (due <= 0) return;
  simBusy = true; lastStep = now;
  const actions = readActions();
  try {
    // A route recording stores one state per native action, so it never batches.
    for (const count of recordActive ? Array(due).fill(1) : batches(due)) {
      if (!sim || !playback.active) break;
      const result = await api('/api/sim/step', { method: 'POST', body: JSON.stringify({ actions, steps: count }) });
      if (!sim) break;
      simPrevious = sim; sim = result.state; episodeReward += result.reward; perf.stepsWindow += count;
      if (recordActive) recording.append(actions, sim);
      noteSimEvents(simPrevious, sim);
      look.observe(simPrevious, sim, lookContext);
      if (sim.terminated || sim.truncated) break;
    }
    if (sim) updateSimulationView();
  } catch (error) { notify(error.message, true); await stopSimulation(); }
  finally { simBusy = false; }
}

// ================================================================ recorded routes
// A loaded route can be scrubbed and played in the viewport (states are shown as recorded, no
// physics) and "Run from here" hands control to the native simulator at the chosen frame by
// replaying the recorded actions server-side.
const routeUI = {};
function buildRoutePanel() {
  const body = $('route-body');
  routeUI.empty = el('div', { className: 'route-empty', textContent: 'No route loaded. Use "Load route" (or drop a .jsonl file on the viewport). Routes come from Record / Export route, or from evaluation logs.' });
  routeUI.play = el('button', { textContent: '▶ Play', title: 'Play or pause the recorded route' });
  routeUI.back = el('button', { textContent: '◀', title: 'Previous frame' });
  routeUI.forward = el('button', { textContent: '▶', title: 'Next frame' });
  routeUI.slider = el('input', { type: 'range', min: 0, max: 0, value: 0, step: 1, ariaLabel: 'Route frame' });
  routeUI.readout = el('span', { className: 'route-readout' });
  routeUI.speed = el('select', { ariaLabel: 'Route speed' });
  for (const speed of [0.25, 0.5, 1, 2, 4, 8, 16]) routeUI.speed.append(el('option', { value: String(speed), textContent: `${speed}×`, selected: speed === 1 }));
  routeUI.loop = el('input', { type: 'checkbox' });
  routeUI.run = el('button', { textContent: '⤓ Run from here', title: 'Re-simulate the recorded actions up to this frame and continue under your control (starts paused)' });
  routeUI.close = el('button', { textContent: 'Close route' });
  routeUI.info = el('div', { className: 'kv' });
  routeUI.notes = el('div');
  routeUI.action = el('div', { className: 'route-action' });
  const transport = el('div', { className: 'route-row' }, routeUI.play, routeUI.back, routeUI.slider, routeUI.forward, routeUI.readout);
  const options = el('div', { className: 'route-row' }, el('label', {}, 'Speed ', routeUI.speed), el('label', {}, routeUI.loop, ' Loop'), routeUI.run, routeUI.close);
  routeUI.mode = el('select', { ariaLabel: 'Route color' });
  for (const [value, label] of [['path', 'Solid path'], ['dwell', 'Time in area'], ['speed', 'Speed']])
    routeUI.mode.append(el('option', { value, textContent: label }));
  routeUI.mode.onchange = () => { buildRouteLine(); updateRouteUI(); };
  routeUI.events = el('select', { ariaLabel: 'Jump to event' });
  routeUI.events.onchange = () => {
    if (routePlayer && !playback.active && routeUI.events.value !== '') {
      routePlayer.pause(); routePlayer.seek(Number(routeUI.events.value)); showRouteFrame(true);
      routeUI.events.value = '';
    }
  };
  routeUI.metric = el('span', { className: 'route-metric' });
  const analysis = el('div', { className: 'route-row' }, routeUI.mode, routeUI.events, routeUI.metric);
  routeUI.panel = el('div', {}, transport, analysis, options, routeUI.action, routeUI.notes, routeUI.info);
  body.replaceChildren(routeUI.empty, routeUI.panel);
  routeUI.play.addEventListener('click', () => { if (routePlayer && !playback.active) { routePlayer.toggle(); showRouteFrame(); } });
  routeUI.back.addEventListener('click', () => { if (routePlayer && !playback.active) { routePlayer.step(-1); showRouteFrame(true); } });
  routeUI.forward.addEventListener('click', () => { if (routePlayer && !playback.active) { routePlayer.step(1); showRouteFrame(true); } });
  routeUI.slider.addEventListener('input', () => { if (routePlayer && !playback.active) { routePlayer.pause(); routePlayer.seek(routeUI.slider.value); showRouteFrame(true); } });
  routeUI.speed.addEventListener('change', () => routePlayer?.setSpeed(Number(routeUI.speed.value)));
  routeUI.loop.addEventListener('change', () => { if (routePlayer) routePlayer.loop = routeUI.loop.checked; });
  routeUI.run.addEventListener('click', () => runFromRoute());
  routeUI.close.addEventListener('click', () => closeRoute());
  updateRouteUI();
}

function routeStatText(label, value) { return el('div', {}, el('span', { textContent: label }), el('b', { textContent: value })); }
function updateRouteUI() {
  if (!routeUI.panel) return;
  const has = Boolean(route), live = playback.active;
  routeUI.empty.hidden = has; routeUI.panel.hidden = !has;
  $('route-badge').hidden = !has;
  if (!has) return;
  const frame = routePlayer.frame, summary = routeCheck.summary;
  routeUI.play.textContent = routePlayer.playing ? '⏸ Pause' : '▶ Play';
  for (const control of [routeUI.play, routeUI.back, routeUI.forward, routeUI.slider]) control.disabled = live;
  routeUI.events.disabled = live || !routeCheck.analysis.events.length;
  const { speed, dwell, peakSeconds } = routeCheck.analysis, index = routePlayer.index;
  const scale = routeUI.mode.value === 'speed' ? '0 – 15 m/s' : '0 – ' + peakSeconds.toFixed(2) + ' s';
  routeUI.metric.classList.toggle('scale', routeUI.mode.value !== 'path');
  routeUI.metric.textContent = (routeUI.mode.value === 'path' ? '' : scale + '  ·  ') +
    speed[index].toFixed(1) + ' m/s  ·  ' + dwell[index].toFixed(2) + ' s in 1 m³';
  routeUI.run.disabled = live || simBusy || !level;
  routeUI.slider.max = routePlayer.lastIndex; routeUI.slider.value = routePlayer.index;
  const seconds = (route.hasStart ? routePlayer.index : routePlayer.index + 1) / 30;
  routeUI.readout.textContent = `frame ${routePlayer.index} / ${routePlayer.lastIndex} · ${seconds.toFixed(2)} s`;
  routeUI.action.textContent = frame.action ? `action [${frame.action.map(x => x.toFixed(2)).join(', ')}]   reward ${frame.reward.toFixed(3)}` : 'start state (no action yet)';
  routeUI.notes.replaceChildren(...[...routeCheck.warnings.map(text => el('div', { className: 'route-warning', textContent: text })),
    ...(routeCheck.verification ? [el('div', { className: routeCheck.verification.ok ? 'route-ok' : 'route-warning', textContent: routeCheck.verification.text })] : [])]);
  routeUI.info.replaceChildren(routeStatText('File', route.name), routeStatText('Level · variant', `${route.level || '—'} · ${route.variant === null ? '—' : route.variant || 'Default'}`),
    routeStatText('Length', `${summary.steps} actions · ${summary.seconds.toFixed(1)} s`), routeStatText('Path', `${summary.distance.toFixed(1)} m`),
    routeStatText('Reward', summary.reward.toFixed(2)), routeStatText('Outcome', summary.success ? 'Completed' : summary.terminated ? 'Game over' : summary.truncated ? 'Time limit' : 'Unfinished'),
    routeStatText('End: stars · coins · deaths', `${summary.stars} · ${summary.coins} · ${summary.deaths}`));
}

function buildRouteLine() {
  if (routeLine) { scene.remove(routeLine); routeLine.geometry.dispose(); routeLine.material.dispose(); routeLine = null; }
  if (!route) return;
  const points = new Float32Array(route.frames.length * 3);
  route.frames.forEach((frame, i) => points.set(frame.state.position, i * 3));
  const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position', new THREE.BufferAttribute(points, 3));
  const mode = routeUI.mode.value, colored = mode !== 'path';
  if (colored) {
    const colors = new Float32Array(points.length), tint = new THREE.Color();
    const { dwell, speed, peakSeconds } = routeCheck.analysis;
    for (let i = 0; i < route.frames.length; i++) {
      const t = mode === 'speed' ? Math.min(1, speed[i] / 15) : Math.sqrt(dwell[i] / peakSeconds);
      tint.setHSL(.52 * (1 - t), .95, .6).toArray(colors, i * 3);
    }
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }
  routeLine = new THREE.Line(geometry, new THREE.LineBasicMaterial({
    color: colored ? 0xffffff : 0xffc857, vertexColors: colored, transparent: true,
    opacity: .95, depthTest: false, depthWrite: false
  }));
  routeLine.renderOrder = 5; routeLine.frustumCulled = false;
  scene.add(routeLine);
}

// Shows the player's current recorded frame in the viewport (not while a live simulation runs).
function showRouteFrame(jumped = false) {
  if (!routePlayer || playback.active) return;
  const entering = !replaying;
  const previous = sim;
  sim = routePlayer.frame.state; replaying = true;
  if (entering || jumped || sim.time < previous?.time) look.clearEffects();
  else if (previous !== sim) look.observe(previous, sim, lookContext);
  $('sim-hud').hidden = false;
  if (entering) { applyAvatarStyle(); updateInspector(); }
  updateSimulationView(); updateModeUI(); updateRouteUI();
}
function routeTick(now) { if (routePlayer && replaying && !playback.active && routePlayer.advance(now)) showRouteFrame(); else if (routePlayer?.playing === false && routeUI.play?.textContent.includes('Pause')) updateRouteUI(); }

async function loadRouteFile(file) {
  try {
    if (playback.active) await stopSimulation();
    const text = await file.text();
    const parsed = parseRoute(text, file.name);
    route = parsed; routePlayer = new RoutePlayer(parsed);
    const analysis = analyzeRoute(parsed.frames);
    routeCheck = { summary: summarize(parsed), warnings: [...parsed.warnings], verification: null, analysis };
    routeUI.events.replaceChildren(new Option('Events (' + analysis.events.length + ')', ''));
    for (const event of analysis.events)
      routeUI.events.add(new Option(event.name + ' · frame ' + event.index, String(event.index)));
    // Switch to the recorded variant when this level has it; a different level is only reported.
    if (typeof parsed.variant === 'string' && parsed.variant !== variant && (level?.variants || []).some(v => v.id === parsed.variant)) {
      variant = parsed.variant; $('variant-select').value = variant; elapsed = 0;
    }
    routeCheck.warnings.push(...compatibility(parsed, level, variant).map(text => `Route ${text}. Load the matching level for faithful playback.`));
    buildRouteLine(); rebuildScene();
    document.querySelector('.dock-tabs [data-tab="route"]').click();
    routePlayer.seek(0); showRouteFrame(true);
    logLine('sim', `Route loaded: ${file.name} · ${parsed.frames.length} frames · ${routeCheck.summary.seconds.toFixed(1)} s`);
    notify(`Route loaded: ${parsed.frames.length} frames`);
  } catch (error) { notify(error.message, true, 9000); logLine('error', error.message); }
}

async function closeRoute() {
  routePlayer?.pause(); route = null; routePlayer = null; routeCheck = null;
  buildRouteLine();
  if (replaying) await stopSimulation();
  updateRouteUI();
}

// Re-simulates the recorded actions up to the current frame, then hands control over (paused).
async function runFromRoute() {
  if (!route || !level || simBusy || playback.active) return;
  routePlayer.pause();
  const index = routePlayer.index, actions = actionsUpTo(route, index), expected = stepsFor(route, index);
  simBusy = true; updateModeUI(); updateRouteUI();
  notify(`Re-simulating ${actions.length} recorded actions…`, false, 10000);
  try {
    prePlayLevel = $('keep-check').checked ? null : structuredClone(level);
    const result = await api('/api/sim/replay', { method: 'POST', body: JSON.stringify({ level, variant, actions }) });
    replaying = false;
    beginSession(result.state, { paused: true });
    episodeReward = result.reward;
    const drift = divergence(routePlayer.frame.state, result.state);
    let text;
    if (result.steps < expected) text = `The episode ended after ${result.steps} of ${expected} actions here, earlier than in the recording: this level or variant does not reproduce the route.`;
    else if (drift === null) text = `Re-simulated ${result.steps} actions.`;
    else if (drift < 0.02) text = `Re-simulation matches the recording at frame ${index} (position differs by ${drift.toFixed(4)} m).`;
    else text = `Re-simulation drifted ${drift.toFixed(2)} m from the recording at frame ${index}: the level, variant or seed differs from when it was recorded.`;
    routeCheck.verification = { ok: result.steps >= expected && drift !== null && drift < 0.02, text };
    logLine('sim', `Run from frame ${index}: ${text}`);
    notify(`Paused at frame ${index}. ${routeCheck.verification.ok ? '' : 'Note: not an exact match. '}Press F6 / Resume to take control.`, !routeCheck.verification.ok, 9000);
  } catch (error) { prePlayLevel = null; notify(error.message, true, 9000); logLine('error', error.message); }
  finally { simBusy = false; updateModeUI(); updateRouteUI(); }
}

// ================================================================ camera & overlays
let cameraSnap = true;
function updateCameraMode(delta) {
  if (!sim || cameraMode === 'free') return;
  const position = vec(sim.position), up = vec(sim.up || [0, 1, 0]).normalize(), forward = vec(sim.facing || [0, 0, 1]).normalize();
  let desired, target;
  if (cameraMode === 'follow') {
    desired = sim.chase_camera ? vec(sim.chase_camera.eye) : position.clone().addScaledVector(forward, -8).addScaledVector(up, 4);
    target = sim.chase_camera ? vec(sim.chase_camera.target) : position.clone().addScaledVector(up, 1);
  }
  else if (cameraMode === 'topdown') { desired = position.clone().addScaledVector(up, 38); target = position.clone(); }
  else { desired = position.clone().addScaledVector(up, .35).addScaledVector(forward, .05); target = position.clone().addScaledVector(forward, 12).addScaledVector(up, .35); }
  const fov = cameraMode === 'follow' ? sim.chase_camera?.fov ?? 48 : 48;
  if (camera.fov !== fov) { camera.fov = fov; camera.updateProjectionMatrix(); }
  const snap = cameraSnap || cameraMode === 'first' || camera.position.distanceToSquared(desired) > 256
    || (cameraMode === 'follow' && sim.chase_camera?.blocked);
  camera.position.lerp(desired, snap ? 1 : 1 - Math.exp(-10 * delta));
  cameraSnap = false;
  camera.up.copy(cameraMode === 'topdown' ? forward : up);
  camera.lookAt(target); controls.target.copy(target);
}
function setCameraMode(mode) {
  cameraSnap = true;
  cameraMode = CAMERA_MODES[mode] ? mode : 'free';
  $('camera-select').value = cameraMode;
  if (cameraMode === 'free') { camera.fov = 48; camera.updateProjectionMatrix(); camera.up.set(0, 1, 0); if (sim) controls.target.copy(vec(sim.position)); }
  controls.enabled = !sim || cameraMode === 'free';
  if (sim) player.visible = resolveStyle(styleId).avatar !== 'hidden' && cameraMode !== 'first';
  saveSettings();
}

let sensorBusy = false, sensorTick = 0;
async function updateSensors() {
  if (!overlays.sensors || !sim || replaying || sensorBusy || ++sensorTick % 3) return;
  sensorBusy = true;
  try {
    const up = vec(sim.up || [0, 1, 0]).normalize(), reference = Math.abs(up.x) < .95 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1);
    const right = reference.sub(up.clone().multiplyScalar(reference.dot(up))).normalize(), forward = new THREE.Vector3().crossVectors(right, up);
    const directions = [];
    for (const pitch of [0, -.5, .5]) for (let i = 0; i < 16; i++) {
      const angle = i / 16 * Math.PI * 2;
      directions.push(right.clone().multiplyScalar(Math.cos(angle)).addScaledVector(forward, Math.sin(angle)).multiplyScalar(Math.cos(pitch)).addScaledVector(up, Math.sin(pitch)).normalize());
    }
    directions.push(up.clone().negate(), up.clone());
    const origin = [...sim.position], range = 14;
    const result = await api('/api/sim/rays', { method: 'POST', body: JSON.stringify({ rays: directions.map(d => [...origin, d.x, d.y, d.z]), range }) });
    if (sim) look.setSensors(origin, directions.map(d => d.toArray()), result.distances, range);
  } catch (error) { setOverlay('sensors', false); notify(`Ray sensors unavailable: ${error.message}`, true); }
  finally { sensorBusy = false; }
}

function setOverlay(name, on) {
  overlays[name] = Boolean(on);
  if (name === 'grid') grid.visible = overlays.grid;
  if (name === 'gravity') { showGravity = overlays.gravity; rebuildScene(); }
  if (name === 'volumes') { showAuxiliary = overlays.volumes; rebuildScene(); }
  if (name === 'signals') rebuildSignalLinks();
  if (name === 'hazardPaths') world.traverse(c => { if (c.userData.hazardPath) c.visible = overlays.hazardPaths; });
  if (name === 'trail' && !on) look.pushTrail([0, 0, 0], false);
  if (name === 'sensors' && !on) look.setSensors(null);
  if (name === 'stats') $('render-stats').hidden = !overlays.stats;
  syncOverlayUI(); saveSettings(); markDirtyRender();
}
const overlayInputs = new Map();
function syncOverlayUI() {
  for (const [name, input] of overlayInputs) input.checked = overlays[name];
  $('gravity-button').classList.toggle('active', overlays.gravity); $('auxiliary-button').classList.toggle('active', overlays.volumes);
}
const el = (tag, props = {}, ...children) => { const node = Object.assign(document.createElement(tag), props); node.append(...children); return node; };
for (const [name, info] of Object.entries(OVERLAYS)) {
  const input = el('input', { type: 'checkbox', checked: overlays[name] });
  input.addEventListener('change', () => setOverlay(name, input.checked));
  $('overlay-list').append(el('label', { className: 'check' }, input, document.createTextNode(info.label))); overlayInputs.set(name, input);
}

// ================================================================ styles & view modes
function applyAvatarStyle() {
  const style = resolveStyle(styleId);
  for (const child of player.children) if (child.userData.detail) child.visible = style.avatar === 'full';
  player.visible = Boolean(sim) && style.avatar !== 'hidden' && cameraMode !== 'first';
  player.traverse(child => { if (child.isMesh) child.castShadow = style.shadows; });
}
function setStyle(id, { quiet = false } = {}) {
  const previous = styleId;
  styleId = STYLES[id] ? id : 'standard';
  const style = resolveStyle(styleId);
  look.setStyle(styleId);
  document.body.classList.remove(...STYLE_ORDER.map(name => `style-${name}`)); document.body.classList.add(`style-${styleId}`);
  $('style-select').value = styleId;
  $('headless-panel').hidden = styleId !== 'headless';
  if (styleId === 'headless' && playback.active && playback.speed !== 'max') { speedBeforeHeadless = playback.speed; setSpeed('max'); }
  else if (previous === 'headless' && speedBeforeHeadless !== null && playback.active) { setSpeed(speedBeforeHeadless); speedBeforeHeadless = null; }
  applyAvatarStyle(); resizeRenderer();
  if (level) { rebuildScene(); frameShadows(); }
  if (!quiet) logLine('info', `Style: ${style.label} — ${style.summary}`);
  renderVisuals(); saveSettings();
}
function frameShadows() {
  const box = new THREE.Box3();
  for (const item of renderObjects) if ((item.group === 'platforms' || item.group === 'meshes') && !isAuxiliary(item.group, item.object)) box.expandByObject(item.node);
  look.fitShadows(box);
}
function setView(id) {
  viewId = VIEW_MODES[id] ? id : 'shaded';
  look.setView(viewId); $('view-select').value = viewId;
  if (level) rebuildScene();
  saveSettings();
}
function resizeRenderer() {
  const host = $('canvas-host');
  if (!host.clientWidth || !host.clientHeight) return;
  camera.aspect = host.clientWidth / host.clientHeight; camera.updateProjectionMatrix();
  renderer.setSize(host.clientWidth, host.clientHeight);
}

// ================================================================ settings, console, stats
const SETTINGS_KEY = 'orbit-rl-editor-v2';
function saveSettings() {
  try {
    const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    localStorage.setItem(SETTINGS_KEY, JSON.stringify({
      style: styleId, view: viewId, theme: themeId, camera: cameraMode, overlays, quality, snap: snapEnabled, snapStep, space: transformSpace,
      live: $('live-check').checked, keep: $('keep-check').checked, auto: $('auto-check').checked,
      layout: { left: css('--left'), right: css('--right'), dock: css('--dock') }
    }));
  } catch (_) { /* private mode */ }
}
function loadSettings() {
  try { return JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}') || {}; } catch (_) { return {}; }
}

function logLine(kind, text) {
  const stamp = new Date().toLocaleTimeString([], { hour12: false });
  logLines.push({ kind, text, stamp }); if (logLines.length > 400) logLines.shift();
  const host = $('console-lines');
  if (!host) return;
  const row = document.createElement('div'); row.className = `log ${kind}`;
  const time = document.createElement('time'); time.textContent = stamp;
  const body = document.createElement('span'); body.textContent = text;
  row.append(time, body); host.append(row);
  while (host.childElementCount > 400) host.firstElementChild.remove();
  host.parentElement.scrollTop = host.parentElement.scrollHeight;
  $('console-count').textContent = String(logLines.length);
}

function kvBox(label, value) { return el('div', {}, el('span', { textContent: label }), el('b', { textContent: value })); }
function renderStatsTab() {
  const body = $('stats-body'); body.replaceChildren();
  const style = resolveStyle(styleId);
  body.append(el('div', { className: 'kv' },
    kvBox('State', replaying ? 'Replay' : playback.state), kvBox('Speed', speedLabel(playback.speed)),
    kvBox('Sim steps / s', playback.active ? perf.stepsPerSecond.toFixed(0) : '—'), kvBox('Sim time', sim ? `${(sim.time || 0).toFixed(2)} s` : '—'),
    kvBox('Episode reward', sim ? episodeReward.toFixed(2) : '—'), kvBox('Native steps', sim ? String(sim.steps ?? '—') : '—'),
    kvBox('Last live reload', reloadInfo ? (reloadInfo.ok ? `${reloadInfo.ms} ms` : 'rejected') : '—'), kvBox('Progress kept', reloadInfo?.ok ? (reloadInfo.adopted ? 'yes' : 'no') : '—'),
    kvBox('Frames / s', style.draw ? perf.fps.toFixed(0) : 'off'), kvBox('Frame cost', style.draw ? `${perf.frameMs.toFixed(1)} ms` : '—'),
    kvBox('Triangles', style.draw ? renderer.info.render.triangles.toLocaleString() : '—'), kvBox('Draw calls', style.draw ? String(renderer.info.render.calls) : '—'),
    kvBox('Style', style.label), kvBox('View', VIEW_MODES[viewId].label)));
}
function updateHeadlessStats() {
  if (styleId !== 'headless') return;
  $('headless-stats').textContent = playback.active ? `${perf.stepsPerSecond.toFixed(0)} steps/s\nt = ${(sim?.time || 0).toFixed(1)} s   reward ${episodeReward.toFixed(1)}\nepisode ${episodeCount + 1}` : 'Press Play to run';
}
function updateRenderStats() {
  if (!overlays.stats) return;
  const info = renderer.info;
  $('render-stats').textContent = `${perf.fps.toFixed(0)} fps · ${perf.frameMs.toFixed(1)} ms\n${info.render.calls} draws · ${info.render.triangles.toLocaleString()} tris\n${info.memory.geometries} geometries · ${info.memory.textures} textures\n${resolveStyle(styleId).label} · ${VIEW_MODES[viewId].label}`;
}
setInterval(() => {
  const now = performance.now();
  if (now - perf.windowStart >= 1000) { perf.stepsPerSecond = playback.active ? perf.stepsWindow * 1000 / (now - perf.windowStart) : 0; perf.stepsWindow = 0; perf.windowStart = now; }
  updateRenderStats(); updateHeadlessStats();
  if (!$('tab-stats').hidden) renderStatsTab();
}, 500);

// ---- Visuals tab: style cards, render quality and the optional texture pack
let packPoll = null;
function renderVisuals() {
  const host = $('visuals-body'); if (!host) return;
  host.replaceChildren();
  const card = el('div', { className: 'visual-card' });
  const options = el('div', { className: 'style-options' });
  for (const id of STYLE_ORDER) {
    const style = STYLES[id];
    const button = el('button', { className: 'style-option' + (id === styleId ? ' active' : '') }, el('b', {}, style.label, el('span', { className: 'cost', textContent: '●'.repeat(style.cost) || '○' })), el('small', { textContent: style.summary }));
    button.addEventListener('click', () => setStyle(id)); options.append(button);
  }
  const qualityLabel = el('span', { textContent: `Render resolution · ${Math.round(quality * 100)}% (lower is faster)` });
  const qualityRow = el('label', { className: 'field' }, qualityLabel);
  const slider = el('input', { type: 'range', min: 25, max: 100, step: 5, value: Math.round(quality * 100) });
  slider.addEventListener('input', () => { quality = Number(slider.value) / 100; look.setQuality(quality); look.applyEnvironment(); resizeRenderer(); qualityLabel.textContent = `Render resolution · ${slider.value}% (lower is faster)`; saveSettings(); });
  qualityRow.append(slider);
  const pack = look.pack, job = pack.job;
  const packBox = el('div', { className: 'visual-card' });
  packBox.append(el('b', { textContent: 'Detailed visual pack (optional)' }));
  packBox.append(el('p', { textContent: pack.installed
    ? `Installed · ${pack.resolution} px textures · ${pack.files} files · ${(pack.bytes / 1048576).toFixed(1)} MB on disk. Used by the Detailed style.`
    : 'Not installed. Detailed still has lighting, shadows, sky, particles and animation, with procedural surface detail. The pack adds PBR textures, normal maps, a sky panorama and water; it is generated locally (no download) and is skipped by git and by the SDK archive unless requested.' }));
  const resolution = el('select', { ariaLabel: 'Texture resolution' });
  for (const [value, text] of [[512, '512 px · about 5 MB'], [1024, '1024 px · about 15 MB'], [2048, '2048 px · about 40 MB']]) resolution.append(el('option', { value, textContent: text, selected: value === (pack.resolution || 1024) }));
  const build = el('button', { textContent: pack.installed ? 'Regenerate' : 'Generate pack', disabled: Boolean(job?.running) });
  build.addEventListener('click', async () => {
    try { look.pack = await api('/api/visual/build', { method: 'POST', body: JSON.stringify({ resolution: Number(resolution.value) }) }); renderVisuals(); pollPack(); } catch (error) { notify(error.message, true); }
  });
  const remove = el('button', { textContent: 'Remove pack', className: 'danger', disabled: !pack.installed || Boolean(job?.running) });
  remove.addEventListener('click', async () => {
    try { await api('/api/visual/remove', { method: 'POST', body: '{}' }); await look.loadPack(); look.setStyle(styleId); if (level) rebuildScene(); renderVisuals(); logLine('info', 'Visual pack removed'); } catch (error) { notify(error.message, true); }
  });
  packBox.append(el('div', { className: 'transform-tools' }, resolution, build, remove));
  if (job?.running) packBox.append(el('div', { className: 'meter' }, el('i', { style: `width:${Math.min(100, (job.lines.length / 21) * 100)}%` })));
  if (job?.lines?.length) packBox.append(el('p', { className: 'empty', textContent: job.lines.slice(-3).join('\n') }));
  const themeRow = el('label', { className: 'field' }, el('span', { textContent: `Environment theme (active: ${resolveTheme(themeId, level)})` }));
  const themeSel = el('select', { ariaLabel: 'Environment theme' });
  for (const id of ENV_THEME_ORDER) themeSel.append(el('option', { value: id, textContent: ENV_THEMES[id].label, selected: id === themeId }));
  themeSel.addEventListener('change', () => { themeId = themeSel.value; look.setTheme(themeId, level); saveSettings(); markDirtyRender(); renderVisuals(); });
  themeRow.append(themeSel);
  card.append(el('b', { textContent: 'Render style' }), options, themeRow, qualityRow, packBox);
  host.append(card);
}
function pollPack() {
  clearTimeout(packPoll);
  packPoll = setTimeout(async () => {
    try {
      const status = await api('/api/visual');
      look.pack = status; renderVisuals();
      if (status.job?.running) { pollPack(); return; }
      if (status.job?.returncode === 0) { await look.loadPack(); look.setStyle(styleId); if (level) rebuildScene(); logLine('info', 'Visual pack ready'); renderVisuals(); }
      else logLine('error', `Visual pack generation failed: ${(status.job?.lines || []).slice(-2).join(' ')}`);
    } catch (error) { notify(error.message, true); }
  }, 700);
}

// ================================================================ editing commands
function insertCopy(group, original) {
  const object = structuredClone(original); object.id = `${String(object.id || 'object').replace(/_copy_\w+$/, '')}_copy_${Date.now().toString(36)}`;
  const key = group === 'gravity_fields' ? 'center' : 'position'; object[key] = [...(object[key] || [0, 0, 0])]; object[key][0] += 1;
  if (group === 'gravity_fields') { if (object.region_center) object.region_center[0] += 1; if (object.end) object.end[0] += 1; }
  if (group === 'enemies' && object.patrol) object.patrol = object.patrol.map(([x, y, z]) => [x + 1, y, z]);
  if (['platforms', 'meshes'].includes(group) && compilePath(object.motion)) { object.motion.path_offset = [...(object.motion.path_offset || [0, 0, 0])]; object.motion.path_offset[0] += 1; }
  level[group] ||= []; level[group].push(object); selected = { group, index: level[group].length - 1 };
  recordStructural({ type: 'insert', group, index: selected.index, object: structuredClone(object) });
  markDirty({ track: false }); rebuildScene();
}
function deleteSelected() {
  if (!selected) return;
  const doomed = selectedObject();
  const dependents = ['switches', 'breakables'].includes(selected.group) ? (level.collectibles || []).filter(item => item.spawn?.source === doomed?.id).map(item => item.id) : [];
  if (dependents.length) { notify(`Cannot delete ${doomed.id}: ${dependents.slice(0, 3).join(', ')}${dependents.length > 3 ? '…' : ''} depend on it via spawn.source.`); return; }
  const { group, index } = selected;
  level[group].splice(index, 1); selected = null;
  recordStructural({ type: 'remove', group, index, object: structuredClone(doomed) });
  markDirty({ track: false }); rebuildScene();
}
function copySelection() { const object = selectedObject(); if (!object) return; clipboard = { group: selected.group, object: structuredClone(object) }; notify(`Copied ${object.id}`); }
function pasteClipboard() { if (!clipboard || !level) return; insertCopy(clipboard.group, clipboard.object); }

// ================================================================ events
$('search').addEventListener('input', renderList);
$('record-button').addEventListener('click', () => {
  if (!sim) return;
  if (!recording) recording = new RouteRecording(level, variant, sim);
  recordActive = !recordActive;
  $('record-button').textContent = recordActive ? '■ End recording' : '● New recording';
  if (recordActive && playback.speed !== 1) { setSpeed(1); notify('Recording stores one state per action, so speed is set to 1×.'); }
  if (!recordActive) { recording.frames.push({ type: 'end', state: structuredClone(sim) }); $('route-export-button').disabled = false; }
  else if (recording.frames.length > 1) recording = new RouteRecording(level, variant, sim);
});
$('route-export-button').addEventListener('click', () => {
  if (!recording) return;
  const url = URL.createObjectURL(new Blob([recording.jsonl()], { type: 'application/x-ndjson' }));
  const link = document.createElement('a'); link.href = url; link.download = `${recording.frames[0].level}-${recording.frames[0].variant}-route.jsonl`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$('json-details').addEventListener('toggle', refreshJsonEditor);
$('level-select').addEventListener('change', async event => { try { await loadLevel(event.target.value); } catch (e) { notify(e.message, true); } });
$('variant-select').addEventListener('change', async event => {
  variant = event.target.value; elapsed = 0; rebuildScene();
  if (playback.active) { logLine('sim', `Variant ${variant || 'Default'} — restarting`); await restartSimulation(); }
});
$('frame-button').addEventListener('click', frameAll);
$('avatar-button').addEventListener('click', () => { avatarAnimation = !avatarAnimation; $('avatar-button').classList.toggle('active', avatarAnimation); });
$('animate-button').addEventListener('click', () => { if (transformMode) { setTransformMode(null); animate = true; } else animate = !animate; $('animate-button').classList.toggle('active', animate); });
$('gravity-button').addEventListener('click', () => setOverlay('gravity', !showGravity));
$('auxiliary-button').addEventListener('click', () => setOverlay('volumes', !showAuxiliary));
$('add-button').addEventListener('click', addObject);
$('save-button').addEventListener('click', () => save().catch(error => notify(error.message, true)));
$('export-button').addEventListener('click', exportLevel);
$('open-button').addEventListener('click', () => $('file-input').click());
$('file-input').addEventListener('change', async event => {
  try {
    const file = event.target.files[0]; if (!file) return;
    if (sim) await stopSimulation();
    const doc = JSON.parse(await file.text());
    if (!doc || typeof doc !== 'object' || Array.isArray(doc)) throw new Error('Invalid level file.');
    level = doc; filename = file.name; useLevel(); markDirty({ track: false });
  } catch (error) { notify(error.message, true); }
  event.target.value = '';
});
$('apply-json').addEventListener('click', () => {
  try {
    const doc = JSON.parse($('object-json').value);
    if (!doc || typeof doc !== 'object' || Array.isArray(doc)) throw new Error('The JSON must contain an object.');
    if (selected) { level[selected.group][selected.index] = doc; markDirty(); rebuildScene(); }
    else { level = doc; useLevel(); markDirty({ track: false }); requestReload(); }
    notify('JSON applied.');
  } catch (error) { notify(error.message, true); }
});
$('duplicate-button').addEventListener('click', () => { const original = selectedObject(); if (original) insertCopy(selected.group, original); });
$('delete-button').addEventListener('click', deleteSelected);
$('play-button').addEventListener('click', () => { if (playback.paused) togglePause(); else startSimulation(); });
$('pause-button').addEventListener('click', togglePause);
$('step-button').addEventListener('click', stepOnce);
$('stop-button').addEventListener('click', () => stopSimulation());
$('apply-now-button').addEventListener('click', () => { pendingEdits = false; reloader.flush(); });
$('live-check').addEventListener('change', () => { if ($('live-check').checked && pendingEdits) { pendingEdits = false; reloader.request(); } updateModeUI(); saveSettings(); });
$('keep-check').addEventListener('change', saveSettings);
$('auto-check').addEventListener('change', saveSettings);
$('speed-select').addEventListener('change', event => setSpeed(event.target.value));
$('style-select').addEventListener('change', event => setStyle(event.target.value));
$('view-select').addEventListener('change', event => setView(event.target.value));
$('camera-select').addEventListener('change', event => setCameraMode(event.target.value));
for (const button of document.querySelectorAll('#tool-group [data-tool]')) button.addEventListener('click', () => setTool(button.dataset.tool));
$('space-button').addEventListener('click', () => { transformSpace = transformSpace === 'world' ? 'local' : 'world'; applyTransformSnap(); saveSettings(); });
$('snap-check').addEventListener('change', () => { snapEnabled = $('snap-check').checked; applyTransformSnap(); saveSettings(); });
$('snap-step').addEventListener('change', () => { snapStep = Number($('snap-step').value); applyTransformSnap(); saveSettings(); });
$('route-load-button').addEventListener('click', () => $('route-input').click());
$('route-input').addEventListener('change', async event => { const file = event.target.files[0]; event.target.value = ''; if (file) await loadRouteFile(file); });
{
  const host = $('canvas-host');
  host.addEventListener('dragover', event => { if ([...(event.dataTransfer?.types || [])].includes('Files')) { event.preventDefault(); document.body.classList.add('drop-route'); } });
  host.addEventListener('dragleave', () => document.body.classList.remove('drop-route'));
  host.addEventListener('drop', async event => { event.preventDefault(); document.body.classList.remove('drop-route'); const file = event.dataTransfer?.files?.[0]; if (file) await loadRouteFile(file); });
}
buildRoutePanel();
setupTraining($('tab-training'));
$('console-clear').addEventListener('click', () => { logLines.length = 0; $('console-lines').replaceChildren(); $('console-count').textContent = '0'; });

for (const tab of document.querySelectorAll('.dock-tabs [data-tab]')) tab.addEventListener('click', () => {
  document.querySelectorAll('.dock-tabs [data-tab]').forEach(other => other.classList.toggle('active', other === tab));
  for (const name of ['console', 'stats', 'route', 'training', 'visuals']) $(`tab-${name}`).hidden = name !== tab.dataset.tab;
  if (tab.dataset.tab === 'stats') renderStatsTab();
  if (tab.dataset.tab === 'visuals') renderVisuals();
});

const shortcuts = [
  ['F5', 'Play / resume'], ['F6', 'Pause / resume'], ['F10', 'Step one action (paused)'], ['F7', 'Apply pending edits now'], ['F8', 'Restart the episode'], ['Esc', 'Stop'],
  ['Q / W / E / R', 'Select / Move / Rotate / Scale (not while playing)'], ['Ctrl+1…4', 'Select / Move / Rotate / Scale (any time)'], ['G', 'Move'],
  ['F', 'Focus selection'], ['Home', 'Frame level'], ['Ctrl+Z / Ctrl+Y', 'Undo / redo'], ['Ctrl+C / V / D', 'Copy / paste / duplicate'], ['Delete', 'Delete selection'], ['Ctrl+S', 'Save level'],
  ['W A S D', 'Move the character while playing'], ['Space · Shift · E', 'Jump · crouch · ability'], ['Alt+click', 'Pick a mesh face']
];
for (const [keysText, action] of shortcuts) $('shortcuts-table').append(el('tr', {}, el('td', { textContent: keysText }), el('td', { textContent: action })));

const joinDialog = createJoinDialog({ api, onJoined: async (file, stages) => {
  if (![...$('level-select').options].some(option => option.value === file)) $('level-select').append(el('option', { value: file, textContent: 'Joined / ' + $('join-name').value }));
  await loadLevel(file);
  for (const s of stages) if (s.lost.length) logLine('warn', `${s.name || s.id}: ${s.lost.join('; ')}`);
} });
const generateDialog = createGenerateDialog({ api, current: () => ({ level, variant }), onOpen: async (document, seed) => {
  if (dirty && !window.confirm('Open the generated course and lose the unsaved changes of this level?')) return false;
  if (sim) await stopSimulation();
  if (route) await closeRoute();
  loadToken += 1;
  const slug = String(document.id || 'course').toLowerCase().replace(/[^a-z0-9]+/g, '_').slice(0, 60);
  // Saving must not replace an earlier course that has the same seed and other settings.
  const taken = new Set([...$('level-select').options].map(option => option.value)), base = `generated/${slug}_s${seed}`;
  let name = `${base}.json`;
  for (let n = 2; taken.has(name); n++) name = `${base}_${n}.json`;
  level = document; filename = name; useLevel(); markDirty({ track: false });
  notify('Generated course opened. Save level keeps it in levels/generated.');
  return true;
} });

// ---- "Can it be finished?": the report shows in the Route tab, its route in the route viewer
const checker = createPoller(api, '/api/measure');
let checking = false, checkMarks = null;
function clearCheck() {
  if (checking) { checking = false; checker.stop().catch(error => logLine('error', error.message)); }
  $('check-button').textContent = 'Can it be finished?'; $('check-report').hidden = true;
  if (checkMarks) { scene.remove(checkMarks); checkMarks.traverse(node => { node.geometry?.dispose(); node.material?.dispose(); }); checkMarks = null; markDirtyRender(); }
}
function markCheck(position, color) {
  checkMarks ??= scene.add(new THREE.Group()).children.at(-1);
  const ring = new THREE.Mesh(new THREE.SphereGeometry(1.1, 12, 8), new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: .7, depthTest: false }));
  ring.position.set(...position); ring.renderOrder = 6; checkMarks.add(ring); markDirtyRender();
}
async function checkCourse() {
  if (!level) return;
  if (checking) { clearCheck(); notify('Check stopped.'); return; }
  clearCheck(); checking = true;
  $('check-button').textContent = '■ Stop check';
  const checked = level, name = level.name || level.id || 'level';
  notify('Searching for a route to the star… up to about 30 s.', false, 30000);
  try {
    const ended = await checker.start({ level, variant, seconds: 30 }, () => {});
    if (!ended || level !== checked) return;
    checking = false; clearCheck();
    if (ended.error) throw new Error(ended.error);
    const { report, frames } = ended.events.find(event => event.type === 'report');
    if (frames.length > 1) await loadRouteFile(new File([routeText(frames)], report.status === 'completed' ? 'found route' : 'furthest attempt'));
    else document.querySelector('.dock-tabs [data-tab="route"]').click();
    $('check-report').replaceChildren(...reportLines(report).map(([label, value]) => routeStatText(label, value)));
    $('check-report').dataset.status = report.status; $('check-report').hidden = false;
    if (report.status === 'completed') { markCheck(report.hardest_section.position, 0xff6b5e); if (report.tightest_jump) markCheck(report.tightest_jump.position, 0xffa94d); }
    else if (report.stopped_at) markCheck(report.stopped_at, 0xff6b5e);
    const text = report.status === 'completed' ? `can be finished; measured difficulty at most ${report.difficulty.toFixed(2)}. Red marks the hardest section, orange the tightest jump.`
      : report.status === 'not_found' ? 'no route found in the time given. That does not prove it is impossible. Red marks where the best attempt stopped.' : report.reason;
    notify(`${name}: ${text}`, false, 9000);
  } catch (error) { checking = false; clearCheck(); notify(error.message, true, 9000); }
}
$('check-button').addEventListener('click', checkCourse);
const actions = {
  generate: () => generateDialog.open(),
  open: () => $('file-input').click(), save: () => save().catch(error => notify(error.message, true)), export: exportLevel,
  undo: () => applyHistory(false), redo: () => applyHistory(true), copy: copySelection, paste: pasteClipboard,
  duplicate: () => $('duplicate-button').click(), delete: deleteSelected, frame: frameAll, focus: focusSelection,
  'toggle-left': () => document.body.classList.toggle('hide-left'), 'toggle-right': () => document.body.classList.toggle('hide-right'), 'toggle-dock': () => document.body.classList.toggle('hide-dock'),
  'reset-layout': () => { for (const name of ['hide-left', 'hide-right', 'hide-dock']) document.body.classList.remove(name); for (const [name, value] of [['--left', '250px'], ['--right', '292px'], ['--dock', '190px']]) document.documentElement.style.setProperty(name, value); saveSettings(); },
  play: () => playback.active ? stopSimulation() : startSimulation(), pause: togglePause, step: stepOnce, 'reload-now': () => { pendingEdits = false; reloader.flush(); },
  join: () => joinDialog.open(),
  shortcuts: () => $('shortcuts-dialog').showModal()
};
for (const button of document.querySelectorAll('[data-action]')) button.addEventListener('click', () => { actions[button.dataset.action]?.(); document.activeElement?.blur(); });

function bindSplitter(id, variable, axis, { min, max, invert = false }) {
  const handle = $(id); let start = 0, base = 0;
  handle.addEventListener('pointerdown', event => { handle.setPointerCapture(event.pointerId); start = axis === 'x' ? event.clientX : event.clientY; base = parseFloat(getComputedStyle(document.documentElement).getPropertyValue(variable)) || 200; handle.classList.add('dragging'); });
  handle.addEventListener('pointermove', event => {
    if (!handle.hasPointerCapture(event.pointerId)) return;
    const delta = (axis === 'x' ? event.clientX : event.clientY) - start;
    document.documentElement.style.setProperty(variable, `${Math.min(max, Math.max(min, base + (invert ? -delta : delta)))}px`);
  });
  handle.addEventListener('pointerup', event => { handle.releasePointerCapture(event.pointerId); handle.classList.remove('dragging'); saveSettings(); });
}
bindSplitter('split-left', '--left', 'x', { min: 150, max: 520 });
bindSplitter('split-right', '--right', 'x', { min: 200, max: 640, invert: true });
bindSplitter('split-bottom', '--dock', 'y', { min: 70, max: 600, invert: true });

let pointerDown;
renderer.domElement.addEventListener('pointerdown', event => { pointerDown = [event.clientX, event.clientY]; });
renderer.domElement.addEventListener('pointerup', event => {
  if (transform.axis || !pointerDown || Math.hypot(event.clientX - pointerDown[0], event.clientY - pointerDown[1]) > 4 || event.button !== 0) return;
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.set((event.clientX - bounds.left) / bounds.width * 2 - 1, -(event.clientY - bounds.top) / bounds.height * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(world.children, true).filter(hit => hit.object.userData.entry && isWorldVisible(hit.object) && !isLocked(hit.object.userData.entry.group, hit.object.userData.entry.object));
  if (event.altKey) {
    const hit = hits.find(h => h.object.userData.entry.group === 'meshes' && Number.isInteger(h.faceIndex));
    if (hit) {
      const entry = hit.object.userData.entry, object = entry.object, state = meshToolState(object);
      state.face = hit.object.userData.sourceFaces?.[hit.faceIndex] ?? hit.faceIndex;
      const p = hit.object.worldToLocal(hit.point.clone()), face = object.triangles[state.face];
      state.vertex = face.reduce((a, b) => p.distanceToSquared(vec(object.vertices[a])) <= p.distanceToSquared(vec(object.vertices[b])) ? a : b);
      inspectorOpen.add('Mesh modeling'); select(entry); return;
    }
  }
  select(hits[0]?.object.userData.entry || null);
});

const GAME_KEYS = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight', 'KeyE', 'KeyQ', 'KeyX', 'KeyR', 'KeyF'];
window.addEventListener('keydown', event => {
  const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName) && !['checkbox', 'range'].includes(document.activeElement.type);
  const command = event.ctrlKey || event.metaKey;
  if (event.code === 'Escape' && sim) { stopSimulation(); return; }
  if (event.code === 'F5') { event.preventDefault(); actions.play(); return; }
  if (event.code === 'F6') { event.preventDefault(); togglePause(); return; }
  if (event.code === 'F7') { event.preventDefault(); actions['reload-now'](); return; }
  if (event.code === 'F8') { event.preventDefault(); restartSimulation(); return; }
  if (event.code === 'F10') { event.preventDefault(); stepOnce(); return; }
  if (typing) return;
  if (command && event.code === 'KeyS') { event.preventDefault(); actions.save(); return; }
  if (command && event.code === 'KeyZ') { event.preventDefault(); applyHistory(event.shiftKey); return; }
  if (command && event.code === 'KeyY') { event.preventDefault(); applyHistory(true); return; }
  if (command && event.code === 'KeyD') { event.preventDefault(); actions.duplicate(); return; }
  if (command && event.code === 'KeyC') { copySelection(); return; }
  if (command && event.code === 'KeyV') { pasteClipboard(); return; }
  if (command && ['Digit1', 'Digit2', 'Digit3', 'Digit4'].includes(event.code)) { event.preventDefault(); setTool(['select', 'translate', 'rotate', 'scale'][Number(event.code.slice(-1)) - 1]); return; }
  if (sim && GAME_KEYS.includes(event.code)) { event.preventDefault(); keys.add(event.code); return; }
  if (event.code === 'Delete') { deleteSelected(); return; }
  if (event.code === 'Home') { frameAll(); return; }
  if (event.code === 'KeyF') focusSelection();
  else if (event.code === 'KeyQ') setTool('select');
  else if (event.code === 'KeyW' || event.code === 'KeyG') setTool(transformMode === 'translate' ? 'select' : 'translate');
  else if (event.code === 'KeyE') setTool(transformMode === 'rotate' ? 'select' : 'rotate');
  else if (event.code === 'KeyR') setTool(transformMode === 'scale' ? 'select' : 'scale');
});
window.addEventListener('keyup', event => keys.delete(event.code));
window.addEventListener('blur', () => keys.clear());
window.addEventListener('beforeunload', event => { if (dirty) event.preventDefault(); });
const resize = new ResizeObserver(resizeRenderer);
resize.observe($('canvas-host'));

// ================================================================ frame loop
function render(now) {
  const style = resolveStyle(styleId);
  const delta = Math.min(clock.getDelta(), .1);
  if (animate && !sim) { elapsed += delta; needsRender = true; }
  if (level) animateObjects(sim?.time ?? elapsed);
  routeTick(now);
  if (sim) { pumpSimulation(now); updateAvatarPresentation(now); updateCameraMode(delta); updateSensors(); needsRender = true; }
  if (style.shadows) look.trackShadows(sim && cameraMode === 'follow' ? vec(sim.position) : null);
  look.update(delta); look.animateSurfaces(world, performance.now() / 1000);
  if (!sim || cameraMode === 'free') controls.update();
  const plan = look.plan();
  if (style.draw && needsRender && (!plan.frameIntervalMs || now - perf.lastDraw >= plan.frameIntervalMs - 1)) {
    const began = performance.now();
    renderer.render(scene, camera);
    needsRender = false;
    perf.frameMs = perf.frameMs * .9 + (performance.now() - began) * .1;
    if (perf.lastDraw) perf.fps = perf.fps * .9 + 1000 / Math.max(1, now - perf.lastDraw) * .1;
    perf.lastDraw = now;
  } else if (!style.draw) perf.fps = 0;
  requestAnimationFrame(render);
}

// ================================================================ boot
const settings = loadSettings();
for (const id of STYLE_ORDER) $('style-select').append(el('option', { value: id, textContent: STYLES[id].label }));
for (const id of VIEW_ORDER) $('view-select').append(el('option', { value: id, textContent: VIEW_MODES[id].label, title: VIEW_MODES[id].hint }));
for (const id of CAMERA_ORDER) $('camera-select').append(el('option', { value: id, textContent: CAMERA_MODES[id].label }));
for (const speed of SPEEDS) $('speed-select').append(el('option', { value: String(speed), textContent: speedLabel(speed), selected: speed === 1 }));
if (settings.layout) for (const [key, value] of Object.entries(settings.layout)) if (/^\d+(\.\d+)?px$/.test(value)) document.documentElement.style.setProperty(`--${key}`, value);
if (settings.overlays) for (const name of Object.keys(overlays)) if (typeof settings.overlays[name] === 'boolean') overlays[name] = settings.overlays[name];
quality = Math.min(1, Math.max(.25, Number(settings.quality) || 1)); look.setQuality(quality);
snapEnabled = Boolean(settings.snap); snapStep = [.25, .5, 1, 2].includes(settings.snapStep) ? settings.snapStep : .5; transformSpace = settings.space === 'local' ? 'local' : 'world';
$('snap-check').checked = snapEnabled; $('snap-step').value = String(snapStep);
if (typeof settings.live === 'boolean') $('live-check').checked = settings.live;
if (typeof settings.keep === 'boolean') $('keep-check').checked = settings.keep;
if (typeof settings.auto === 'boolean') $('auto-check').checked = settings.auto;
applyTransformSnap();
$('avatar-button').classList.toggle('active', avatarAnimation);
for (const child of player.children) if (child !== body && child !== facingIndicator) child.userData.detail = true;
grid.visible = overlays.grid; showGravity = overlays.gravity; showAuxiliary = overlays.volumes; $('render-stats').hidden = !overlays.stats; syncOverlayUI();
await look.loadPack();
cameraMode = CAMERA_MODES[settings.camera] ? settings.camera : 'free'; $('camera-select').value = cameraMode;
viewId = VIEW_MODES[settings.view] ? settings.view : 'shaded'; look.setView(viewId); $('view-select').value = viewId;
themeId = ENV_THEMES[settings.theme] ? settings.theme : 'auto'; look.setTheme(themeId, null);
controls.addEventListener('change', markDirtyRender);
transform.addEventListener('change', markDirtyRender);
window.addEventListener('resize', markDirtyRender);
setStyle(STYLES[settings.style] ? settings.style : 'standard', { quiet: true });
renderVisuals(); updateModeUI(); updateHistoryButtons();
requestAnimationFrame(render);

try {
  const [data, catalog] = await Promise.all([api('/api/levels'), api('/api/actors').catch(() => ({}))]);
  actorCatalog = catalog;
  joinDialog.setLevels(data.levels);
  for (const item of data.levels) { const option = document.createElement('option'); option.value = item.file; option.textContent = item.file.startsWith('active/') ? 'Active / ' + item.name : item.name; $('level-select').append(option); }
  if (data.levels.length) {
    const requested = new URLSearchParams(location.search).get('level');
    await loadLevel(data.levels.find(item => item.file === requested)?.file || data.levels[0].file);
    $('level-select').disabled = false;
  }
  else { $('level-title').textContent = 'No levels found'; notify('Use Open JSON or add files to levels/.', true, 10000); }
  logLine('info', look.pack.installed ? `Visual pack: ${look.pack.resolution}px, ${(look.pack.bytes / 1048576).toFixed(0)} MB` : 'Visual pack not installed (optional) — Detailed uses procedural surface detail.');
} catch (error) { notify(`Failed to load: ${error.message}`, true, 10000); }
