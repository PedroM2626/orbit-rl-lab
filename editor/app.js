import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { TransformControls } from './vendor/TransformControls.js';
import { collectibleVisible, runtimeEffects, RouteRecording, characterChoices, powerupItems, facingHeading, avatarPose, avatarStatus } from './runtime.mjs';
import {waterBox, moveWater, waterRectangle} from './authoring.mjs';
import {meshPrimitive, meshSetVertex, meshAddVertex, meshRemoveVertex, meshSetFace, meshAddFace, meshRemoveFace, meshScale, meshExtrude} from './mesh_authoring.mjs';

const $ = (id) => document.getElementById(id);
const groups = ['platforms', 'meshes', 'collectibles', 'enemies', 'hazards', 'gravity_fields', 'waypoints', 'switches', 'breakables', 'poles', 'hearts', 'refills', 'launchers', 'gravity_roads'];
const labels = { platforms: 'PLATFORM', meshes: 'MESH', collectibles: 'COLLECTIBLE', enemies: 'ENEMY', hazards: 'HAZARD', gravity_fields: 'GRAVITY', waypoints: 'WAYPOINT', switches: 'SWITCH', breakables: 'BREAKABLE', launchers: 'LAUNCH STAR' };
const icons = { platforms: '▱', meshes: '△', collectibles: '●', enemies: '◉', hazards: '▲', gravity_fields: '◎', waypoints: '◆', switches: '⬣', breakables: '▣', launchers: '✦' };
labels.refills = 'REFILL'; icons.refills = '◈';
labels.gravity_roads = 'GRAVITY BEAM'; icons.gravity_roads = '⇧';
const palette = { stone: 0x7790a3, metal: 0x7e9aab, wood: 0xb17b50, clock: 0x8f7956, clockwork: 0xa18a60, copper: 0xc1885c, gold: 0xdfbb5f, candy: 0xe8a6c9, cake: 0xe9c6b0, chocolate: 0x80584a, cookie: 0xc49a69, moon: 0x9babc4, lava_rock: 0x716582, ice: 0x8edadd, lava: 0xe86e44, grass: 0x6aaf8d, default: 0x5c8c9e };
let level = null, filename = '', selected = null, dirty = false, variant = '', showGravity = false, loadToken = 0;
let animate = true, elapsed = 0, sim = null, simBusy = false, lastStep = 0, statusTimer;
let transformMode = null, resumeAnimation = true;
let meshXray = true;
let avatarAnimation = true;
let showAuxiliary = false;
let recording = null, recordActive = false;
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
  controls.enabled = !event.value;
  if (!event.value) updateInspector();
});
transform.addEventListener('objectChange', () => {
  const object = selectedObject();
  const item = renderObjects.find(entry => selected?.group === entry.group && selected?.index === entry.index);
  if (!object || !item || sim) return;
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
  markDirty(); refreshSelection();
});
const ambient = new THREE.HemisphereLight(0xd6edff, 0x192e39, 2.8);
scene.add(ambient);
const sun = new THREE.DirectionalLight(0xffedcd, 3.4);
sun.position.set(40, 100, 50);
scene.add(sun);
const fill = new THREE.DirectionalLight(0x83b9ff, 1.7);
fill.position.set(-40, 20, -40);
scene.add(fill);
const world = new THREE.Group();
scene.add(world);
const effects = new THREE.Group();
scene.add(effects);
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
const nose = new THREE.Mesh(new THREE.SphereGeometry(.10, 8, 6), head.material);
nose.position.set(0, .98, .25); player.add(nose);
for (const x of [-.09, .09]) {
  const eye = new THREE.Mesh(new THREE.BoxGeometry(.045, .075, .035), new THREE.MeshBasicMaterial({color: 0x152938}));
  eye.position.set(x, 1.04, .222); player.add(eye);
}
const limbs = [];
for (const x of [-1, 1]) {
  const pivot = new THREE.Group(); pivot.position.set(x * .18, .35, 0);
  const leg = new THREE.Mesh(new THREE.BoxGeometry(.18, .25, .2), bodyMaterial); leg.position.y = -.1;
  const boot = new THREE.Mesh(new THREE.BoxGeometry(.2, .12, .3), new THREE.MeshStandardMaterial({color: 0x634631})); boot.position.set(0, -.25, .04);
  pivot.add(leg, boot); player.add(pivot); limbs.push(pivot);
  const arm = new THREE.Mesh(new THREE.BoxGeometry(.13, .35, .13), hat.material); arm.position.set(x * .33, .55, 0); player.add(arm); limbs.push(arm);
}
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
  const pose = avatarPose(sim, avatarAnimation, (sim.time || 0) + Math.min(.033, Math.max(0, now-lastStep)/1000));
  limbs[0].rotation.x = pose.left; limbs[1].rotation.x = -pose.left;
  limbs[2].rotation.x = pose.right; limbs[3].rotation.x = -pose.right;
  body.rotation.x = pose.lean; body.position.y = .47 + pose.bob;
}
player.visible = false;
scene.add(player);

function notify(message, error = false, duration = 4500) {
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
function isVisibleEntry(group, object) { return isActive(object) && (group !== 'gravity_fields' || showGravity) && (!isAuxiliary(group, object) || showAuxiliary); }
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
  return total > 1e-6 ? { points, lengths, total, speed: motion.path_speed, phase: motion.path_phase || 0, loop: Boolean(motion.path_loop), once: Boolean(motion.path_once), offset: vec(motion.path_offset) } : null;
}

function samplePath(path, time) {
  const cycle = path.total * (path.loop ? 1 : 2);
  let distance = ((time * path.speed + path.phase) % cycle + cycle) % cycle;
  if (path.once) distance = Math.min(Math.max(time * path.speed + path.phase, 0), path.total);
  else if (!path.loop && distance > path.total) distance = path.total * 2 - distance;
  let low = 0, high = path.points.length - 1;
  while (high - low > 1) { const middle = (low + high) >> 1; if (path.lengths[middle] <= distance) low = middle; else high = middle; }
  const length = path.lengths[high] - path.lengths[low];
  return path.points[low].clone().lerp(path.points[high], length > 1e-6 ? (distance - path.lengths[low]) / length : 0).add(path.offset);
}

function disposeTree(root) {
  root.traverse(child => {
    child.geometry?.dispose();
    if (Array.isArray(child.material)) child.material.forEach(m => m.dispose());
    else child.material?.dispose();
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
    if (meshXray && (object.triangles?.length || 0) <= 40000) root.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 20), new THREE.LineBasicMaterial({ color: 0x9cc6e6, transparent: true, opacity: .48 })));
  } else if (group === 'platforms') {
    geometry = object.shape === 'sphere' ? new THREE.SphereGeometry(object.radius || 1, 32, 20) : new THREE.BoxGeometry(...(object.size || [2, .5, 2]));
    material = new THREE.MeshStandardMaterial({ ...materialOptions, color: palette[object.material] || palette.default });
    const mesh = new THREE.Mesh(geometry, material);
    root.add(mesh);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 25), new THREE.LineBasicMaterial({ color: 0xd8f9ff, transparent: true, opacity: .16 }));
    root.add(edges);
  } else if (group === 'collectibles') {
    if (isStar(object)) {
      geometry = makeStar(Math.max(.32, object.radius || .5));
      material = new THREE.MeshStandardMaterial({ color: 0xffe57c, emissive: 0x9d6712, emissiveIntensity: .5, roughness: .22, metalness: .55 });
    } else if (Object.values(powerupItems).flat().includes(object.kind) || ['cloud_flower', 'yoshi_egg'].includes(object.kind)) {
      const radius = Math.max(.25, object.radius || .4);
      const colors = {power_flower:0xff9fc2, feather_flower:0x83ccff, fire_flower:0xff683e, ice_flower:0x6fe8ff, bee_mushroom:0xffd542, boo_mushroom:0xdbe2ff, spring_mushroom:0xdd79fa, rock_mushroom:0x99a6ae, mega_mushroom:0xff9855, cloud_flower:0xf1f7ff, cap_mario:0xeb5c61, cap_luigi:0x49bf64, cap_wario:0xffd64b, metal_cap:0xa9bac9, vanish_cap:0x75a9f5, wing_cap:0xf98583, yoshi_egg:0x73dc8b};
      const color = colors[object.kind] || 0x8ce5b6;
      if (object.kind.endsWith('_mushroom') || object.kind.includes('cap')) {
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
    const axis = vec(object.axis || [0,1,0]).normalize(), length = object.length || 25;
    const beam = new THREE.Mesh(new THREE.CylinderGeometry(.12,.12,length,8),new THREE.MeshStandardMaterial({color:0x60dafa,emissive:0x175879}));
    beam.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),axis);
    beam.position.copy(axis.multiplyScalar(-length/2)); root.add(beam);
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
    geometry = object.kind === 'thwomp' ? new THREE.BoxGeometry(r * 1.6, r * 2, r * 1.6) : new THREE.SphereGeometry(r, 12, 8);
    material = new THREE.MeshStandardMaterial({ color: object.kind === 'boss' ? 0xb56ab8 : 0xd47c6c, roughness: .8 });
    root.add(new THREE.Mesh(geometry, material));
    for (const x of [-1, 1]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(r * .13, 6, 4), new THREE.MeshBasicMaterial({ color: 0xffe6cd }));
      eye.position.set(x * r * .3, r * .18, r * .82);
      root.add(eye);
    }
  } else if (group === 'hazards') {
    geometry = new THREE.BoxGeometry(...(object.size || [2, .2, 2]));
    material = new THREE.MeshStandardMaterial({ color: object.kind === 'kill' ? 0xa267a5 : 0xef6550, emissive: 0x662319, emissiveIntensity: .45, transparent: true, opacity: .72, roughness: .5 });
    root.add(new THREE.Mesh(geometry, material));
    root.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({ color: 0xffba84, transparent: true, opacity: .5 })));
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
    const surface = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0x3aa0ff, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
    surface.userData.water = true;
    world.add(surface);
  }
  if (!keepSelection) selected = null;
  refreshSelection();
  renderList();
  updateInspector();
}

function refreshSelection() {
  const found = renderObjects.find(o => selected && o.group === selected.group && o.index === selected.index);
  selectionBox.visible = Boolean(found?.node.visible);
  if (found) selectionBox.setFromObject(found.node);
  const supportsMode = found && (transformMode === 'translate' || transformMode === 'rotate' && ['platforms', 'meshes', 'hazards', 'gravity_fields'].includes(found.group));
  if (supportsMode && found.node.visible && !sim) {
    transform.setMode(transformMode);
    if (transform.object !== found.node) transform.attach(found.node);
  } else if (transform.object) transform.detach();
  if (found?.group === 'meshes' && !sim) {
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
  if (!transformMode && mode) { resumeAnimation = animate; animate = false; }
  if (transformMode && !mode) animate = resumeAnimation;
  transformMode = mode;
  $('animate-button').classList.toggle('active', animate);
  refreshSelection(); updateInspector();
}

function renderList() {
  const filter = $('search').value.toLowerCase();
  const list = $('object-list');
  list.replaceChildren();
  const all = entries();
  $('object-count').textContent = all.length;
  for (const entry of all) {
    const { object, group, index } = entry;
    const name = object.id || `${group}_${index}`;
    if (!`${name} ${object.kind || ''} ${group}`.toLowerCase().includes(filter)) continue;
    const row = document.createElement('button');
    row.className = 'object-row' + (selected?.group === group && selected?.index === index ? ' selected' : '');
    row.role = 'option';
    row.setAttribute('aria-selected', String(selected?.group === group && selected?.index === index));
    row.style.opacity = isActive(object) ? isAuxiliary(group, object) && !showAuxiliary ? '.48' : '1' : '.36';
    if (isAuxiliary(group, object)) row.title = 'Auxiliary volume: use Volumes to show it. Its collision stays active in the simulator.';
    const icon = document.createElement('span');
    icon.className = 'object-icon';
    icon.textContent = isStar(object) ? '★' : icons[group];
    icon.style.color = group === 'collectibles' ? ({ red_coin: '#f98f84', purple_coin: '#b88cf5', blue_coin: '#6db7ff' }[object.kind] || '#ffd775') : group === 'enemies' ? '#e28b7e' : group === 'gravity_fields' ? '#8dcce7' : group === 'waypoints' ? '#b59cf5' : group === 'switches' ? '#6db7ff' : group === 'breakables' ? '#e0a26b' : '#8fadc4';
    const label = document.createElement('span');
    label.textContent = name;
    label.style.overflow = 'hidden';
    label.style.textOverflow = 'ellipsis';
    row.append(icon, label);
    row.addEventListener('click', () => select(entry));
    row.addEventListener('dblclick', () => { select(entry); focusSelection(); });
    list.append(row);
  }
}

function select(entry) {
  selected = entry ? { group: entry.group, index: entry.index } : null;
  refreshSelection();
  renderList();
  updateInspector();
}

function markDirty() {
  dirty = true;
  $('save-button').textContent = 'Save level •';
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
    if (sim) return;
    const before=capture();
    try { fn(); state.undo.push(before); if(state.undo.length>8)state.undo.shift(); markDirty(); rebuildScene(); }
    catch(error) {restore(before);notify(error.message,true);updateInspector();refreshSelection();}
  };
  const button=(label,fn,disabled=false)=>{const b=document.createElement('button');b.textContent=label;b.disabled=Boolean(sim)||disabled;b.addEventListener('click',fn);details.append(b);};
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
  button('Undo mesh edit',()=>{if(sim)return;const before=state.undo.pop();if(before){restore(before);markDirty();rebuildScene();}},!state.undo.length);
}

function environmentTools(panel) {
  const section = title => {
    const details=document.createElement('details'); details.className='json-panel';
    details.dataset.tool=title;details.open=inspectorOpen.has(title);
    const summary=document.createElement('summary'); summary.textContent=title;
    details.append(summary); panel.append(details); return details;
  };
  const action = (panel,title,fn) => {
    const button=document.createElement('button'); button.textContent=title; button.disabled=Boolean(sim);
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

function updateInspector() {
  const panel = $('inspector-content');
  for(const details of panel.querySelectorAll('details[data-tool]')) {
    if(details.open)inspectorOpen.add(details.dataset.tool);else inspectorOpen.delete(details.dataset.tool);
  }
  panel.replaceChildren();
  const object = selectedObject();
  $('selected-type').textContent = selected ? labels[selected.group] : 'LEVEL';
  $('duplicate-button').disabled = !object || Boolean(sim);
  $('delete-button').disabled = !object || Boolean(sim);
  $('apply-json').disabled = Boolean(sim);
  $('object-json').disabled = Boolean(sim);
  $('add-button').disabled = Boolean(sim);
  $('add-kind').disabled = Boolean(sim);
  if (!level) return;
  const heading = document.createElement('h2'); heading.textContent = object?.id || level.name; panel.append(heading);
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
      select.disabled = Boolean(sim) || hasExplicitSpawn;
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
    const characterSelect = document.createElement('select'); characterSelect.disabled = Boolean(sim);
    for (const ch of characterChoices(level.physics_profile)) { const option = document.createElement('option'); option.value = ch; option.textContent = ch[0].toUpperCase()+ch.slice(1); characterSelect.append(option); }
    characterSelect.value = currentVariant()?.character || level.character || 'mario';
    characterSelect.addEventListener('change', () => { const v = currentVariant(); if (v) v.character = characterSelect.value; else level.character = characterSelect.value; markDirty(); });
    characterRow.append(characterSelect); panel.append(characterRow);
    const help = document.createElement('p'); help.className = 'empty'; help.textContent = 'Select an object in the scene or in the list to edit position, rotation and properties. The JSON keeps every level field.'; panel.append(help);
    environmentTools(panel);
    for (const key of ['reward', 'water', 'clones', 'fludd', 'cloud', 'yoshi', 'player_physics', 'powerups']) {
      const details = document.createElement('details'); details.className = 'json-panel';
      const title = document.createElement('summary'); title.textContent = `${key} JSON`;
      const input = document.createElement('textarea'); input.spellcheck = false; input.value = JSON.stringify(level[key] ?? null, null, 2); input.disabled = Boolean(sim);
      const apply = document.createElement('button'); apply.textContent = 'Apply'; apply.disabled = Boolean(sim);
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
      for (const [mode, title] of [['translate', '↔ Move · G'], ['rotate', '↻ Rotate · R']]) {
        if (mode === 'rotate' && !['platforms', 'meshes', 'hazards', 'gravity_fields'].includes(selected.group)) continue;
        const button = document.createElement('button'); button.textContent = title; button.disabled = Boolean(sim);
        button.classList.toggle('active', transformMode === mode);
        button.addEventListener('click', () => setTransformMode(transformMode === mode ? null : mode)); tools.append(button);
      }
      panel.append(tools);
    }
    const change = (key, next) => { object[key] = next; markDirty(); rebuildScene(); };
    panel.append(makeField('Identifier', object.id, next => change('id', next)));
    if (object.kind) panel.append(makeField('Type', object.kind, next => change('kind', next)));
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
  panel.querySelectorAll('input').forEach(input => { input.disabled = Boolean(sim); });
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

function useLevel() {
  dirty = false; elapsed = 0; selected = null;
  $('play-button').disabled = false;
  $('coordinates').textContent = 'Y ↑';
  $('save-button').textContent = 'Save level';
  variant = level.default_variant || level.variants?.[0]?.id || '';
  $('variant-select').replaceChildren();
  for (const v of level.variants?.length ? level.variants : [{ id: '', name: 'Default' }]) {
    const option = document.createElement('option'); option.value = v.id; option.textContent = v.name || v.id; $('variant-select').append(option);
  }
  $('variant-select').value = variant;
  updateTitles(); rebuildScene(false); frameAll();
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
  scene.fog.density = .7 / Math.max(size.length() * 4, 1000);
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(.9, .65, 1).normalize().multiplyScalar(distance));
  controls.update();
  grid.position.y = Math.min(-.02, box.min.y - .06);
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
    node.scale.setScalar(group === 'waypoints' && sim?.next_waypoint === object.id ? 1.12 + Math.sin(time * 6) * .06 : 1);
    const editing = transformMode && !sim && selected?.group === group && selected?.index === item.index;
    const pose = ['platforms', 'meshes'].includes(group) ? sim?.mesh_poses?.[object.id] : null;
    if (group === 'meshes' && sim) {
      // Simulation state wins: triggered, tilting and falling meshes are posed by the simulator.
      const signals = new Set(sim.active_signals || []);
      if ((sim.collapsed_meshes || []).includes(object.id) || (sim.hidden_meshes || []).includes(object.id) || (object.require_signal && !signals.has(object.require_signal)) || (object.block_signal && signals.has(object.block_signal))) node.visible = false;
      node.scale.set(...(pose?.scale ?? [1, 1, 1]));
      if (pose) { node.position.copy(vec(pose.position)); node.quaternion.set(...pose.rotation); }
    }
    if (group === 'platforms' && pose) { node.position.copy(vec(pose.position)); node.quaternion.set(...pose.rotation); }
    if (object.motion && !editing && !pose && ['platforms', 'meshes'].includes(group)) {
      const motion = object.motion;
      if (item.pathData) node.position.copy(samplePath(item.pathData, scaled));
      const axis = vec(motion.axis || [0, 1, 0]).normalize();
      const phase = (motion.speed || 0) * scaled + (motion.phase || 0);
      if (motion.kind === 'rotate' || motion.kind === 'swing') node.quaternion.copy(new THREE.Quaternion().setFromAxisAngle(axis, motion.kind === 'swing' ? Math.sin(phase) * (motion.amplitude || 0) : phase)).multiply(baseQuaternion);
      else if (motion.kind === 'ping_pong') node.position.addScaledVector(axis, Math.sin(phase) * (motion.amplitude || 0));
    }
    if (group === 'gravity_fields' && node.visible) updateGravityVisual(node, object);
    if (group === 'collectibles' && !editing) node.rotateY(time * 1.7);
    if (group === 'enemies' && object.kind === 'thwomp' && !editing) node.position.y += Math.max(0, Math.sin(scaled * (object.speed || 0))) * 3;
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
  if (!level || sim) return;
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
  markDirty(); rebuildScene(); notify(`${id} added.`);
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

async function startSimulation() {
  if (!level || simBusy) return;
  if (transformMode) setTransformMode(null);
  simBusy = true;
  $('play-button').disabled = true;
  $('play-button').textContent = 'Loading…';
  notify('Preparing collision and native simulation…', false, 10000);
  try {
    const result = await api('/api/sim/start', { method: 'POST', body: JSON.stringify({ level, variant }) });
    sim = result.state; lastStep = 0; player.visible = true;
    recording = null; recordActive = false; $('route-export-button').disabled = true;
    $('record-button').disabled = false;
    $('play-button').textContent = '■ Stop'; $('play-button').classList.add('active');
    $('sim-hud').hidden = false;
    $('variant-select').disabled = true;
    updateInspector(); updateSimulationView();
    notify(level.physics_profile === 'sunshine' ? 'WASD: move · Space: jump · Shift: crouch · E: spray · Q: dive · X: nozzle · R/F: aim · Esc: stop' : 'WASD: move · Space: jump · Shift: crouch · E: ability / spin / tongue · Esc: stop', false, 10000);
    renderer.domElement.tabIndex = 0; renderer.domElement.focus();
    controls.target.copy(vec(sim.position)); camera.position.copy(vec(sim.position)).add(new THREE.Vector3(10, 8, 12));
  } catch (error) { notify(error.message, true, 9000); }
  finally { simBusy = false; $('play-button').disabled = false; if (!sim) $('play-button').textContent = '▶ Play'; }
}

async function stopSimulation() {
  sim = null; player.visible = false; keys.clear();
  if (recordActive && recording) $('route-export-button').disabled = false;
  recordActive = false; effects.visible = false;
  $('record-button').disabled = true; $('record-button').textContent = '● Record';
  $('play-button').textContent = '▶ Play'; $('play-button').classList.remove('active');
  $('sim-hud').hidden = true; $('variant-select').disabled = false;
  $('coordinates').textContent = 'Y ↑';
  try { await api('/api/sim/stop', { method: 'POST', body: '{}' }); } catch (_) { /* The server may already be shut down. */ }
  rebuildScene();
}

function updateSimulationView() {
  if (!sim) return;
  effects.visible = true;
  for (const node of effectPool.values()) node.visible = false;
  for (const effect of runtimeEffects(level, sim)) {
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
  player.position.addScaledVector(up, sim.avatar?.power === 'mega' ? -1.2 : -.55);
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
  $('sim-hud').textContent = `${sim.avatar?.character || level.character || 'mario'} · facing ${facingHeading(sim).toFixed(0)}° · (${(sim.facing || [0,0,1]).map(x => x.toFixed(2)).join(', ')})${avatarStatus(sim) ? ` · ${avatarStatus(sim)}` : ''}\n♥ ${sim.health ?? 8}   ● ${sim.coins ?? 0}${level?.collectibles?.some(c => c.kind === 'purple_coin') ? `   ◈ ${sim.purple_coins ?? 0}` : ''}${level?.collectibles?.some(c => c.kind === 'blue_coin') ? `   ◇ ${sim.blue_coins ?? 0}` : ''}   ★ ${sim.stars ?? 0}   ${(sim.time || 0).toFixed(1)}s${sim.success ? '   LEVEL COMPLETE' : sim.terminated ? '   GAME OVER' : sim.truncated ? '   TIME LIMIT' : ''}${waypointHud}${sim.riding_yoshi ? '\nYoshi · hold jump to flutter · crouch + jump to dismount' : ''}${sim.launcher ? '\nLaunch star flight' : ''}${sim.diving ? ' · Dive' : sim.wall_sliding ? ' · Wall slide' : ''}${sim.cloud_form ? `\n☁ Cloud Mario · ${sim.cloud_charges} clouds left` : ''}${level.fludd && isActive(level.fludd) ? `\nFLUDD ${sim.nozzle || level.fludd.nozzle} · ${Math.round(100 * sim.water / (level.fludd.water_max ?? 100))}% water${sim.in_water ? ' · Swimming' : ''}` : ''}`;
  if (sim.air && (sim.air.underwater || sim.air.fraction < 1)) {
    $('sim-hud').textContent += `\nAir ${Math.round(100 * sim.air.fraction)}% · ${sim.air.underwater ? 'Underwater' : 'Recovering'}`;
  }
  const target = vec(sim.position);
  const delta = target.clone().sub(controls.target);
  controls.target.addScaledVector(delta, .2); camera.position.addScaledVector(delta, .2);
  $('coordinates').textContent = sim.position?.map((n, i) => `${['X', 'Y', 'Z'][i]} ${n.toFixed(1)}`).join('  ') || 'Y ↑';
}

async function stepSimulation(now) {
  if (!sim || simBusy || sim.terminated || sim.truncated || now - lastStep < 1000 / 30) return;
  lastStep = now; simBusy = true;
  const actions = [Number(keys.has('KeyD')) - Number(keys.has('KeyA')), Number(keys.has('KeyS')) - Number(keys.has('KeyW')), Number(keys.has('Space')), Number(keys.has('ShiftLeft') || keys.has('ShiftRight')), Number(keys.has('KeyE'))];
  if (level.physics_profile === 'sunshine') actions.push(Number(keys.has('KeyQ')), Number(keys.has('KeyX')), Number(keys.has('KeyR')) - Number(keys.has('KeyF')));
  try {
    const result = await api('/api/sim/step', { method: 'POST', body: JSON.stringify({ actions, steps: 1 }) });
    // Ignore a delayed response if the user stopped during this request.
    if (sim) { sim = result.state; if (recordActive) recording.append(actions, sim); updateSimulationView(); }
  } catch (error) { notify(error.message, true); await stopSimulation(); }
  finally { simBusy = false; }
}

$('search').addEventListener('input', renderList);
$('record-button').addEventListener('click', () => {
  if (!sim) return;
  if (!recording) recording = new RouteRecording(level, variant, sim);
  recordActive = !recordActive;
  $('record-button').textContent = recordActive ? '■ End recording' : '● New recording';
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
$('variant-select').addEventListener('change', event => { variant = event.target.value; elapsed = 0; rebuildScene(); });
$('frame-button').addEventListener('click', frameAll);
$('avatar-button').addEventListener('click', () => { avatarAnimation = !avatarAnimation; $('avatar-button').classList.toggle('active', avatarAnimation); });
$('animate-button').addEventListener('click', () => { if (transformMode) { setTransformMode(null); animate = true; } else animate = !animate; $('animate-button').classList.toggle('active', animate); });
$('gravity-button').addEventListener('click', () => { showGravity = !showGravity; $('gravity-button').classList.toggle('active', showGravity); rebuildScene(); });
$('auxiliary-button').addEventListener('click', () => { showAuxiliary = !showAuxiliary; $('auxiliary-button').classList.toggle('active', showAuxiliary); rebuildScene(); });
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
    level = doc; filename = file.name; useLevel(); markDirty();
  } catch (error) { notify(error.message, true); }
  event.target.value = '';
});
$('apply-json').addEventListener('click', () => {
  try {
    const doc = JSON.parse($('object-json').value);
    if (!doc || typeof doc !== 'object' || Array.isArray(doc)) throw new Error('The JSON must contain an object.');
    if (selected) level[selected.group][selected.index] = doc;
    else { level = doc; useLevel(); }
    markDirty(); rebuildScene(); notify('JSON applied.');
  } catch (error) { notify(error.message, true); }
});
$('duplicate-button').addEventListener('click', () => {
  const original = selectedObject(); if (!original || sim) return;
  const object = structuredClone(original); object.id = `${object.id || 'object'}_copy_${Date.now().toString(36)}`;
  { const key = selected.group === 'gravity_fields' ? 'center' : 'position'; object[key] = [...(object[key] || [0, 0, 0])]; object[key][0] += 1;
    if (selected.group === 'gravity_fields') { if (object.region_center) object.region_center[0] += 1; if (object.end) object.end[0] += 1; }
    if (selected.group === 'enemies' && object.patrol) object.patrol = object.patrol.map(([x, y, z]) => [x + 1, y, z]);
    if (['platforms', 'meshes'].includes(selected.group) && compilePath(object.motion)) { object.motion.path_offset = [...(object.motion.path_offset || [0, 0, 0])]; object.motion.path_offset[0] += 1; }
  }
  level[selected.group].push(object); selected.index = level[selected.group].length - 1;
  markDirty(); rebuildScene();
});
$('delete-button').addEventListener('click', () => {
  if (!selected || sim) return;
  const doomed = selectedObject();
  const dependents = ['switches', 'breakables'].includes(selected.group) ? (level.collectibles || []).filter(item => item.spawn?.source === doomed?.id).map(item => item.id) : [];
  if (dependents.length) { notify(`Cannot delete ${doomed.id}: ${dependents.slice(0, 3).join(', ')}${dependents.length > 3 ? '…' : ''} depend on it via spawn.source.`); return; }
  level[selected.group].splice(selected.index, 1); selected = null; markDirty(); rebuildScene(); });
$('play-button').addEventListener('click', () => sim ? stopSimulation() : startSimulation());

let pointerDown;
renderer.domElement.addEventListener('pointerdown', event => { pointerDown = [event.clientX, event.clientY]; });
renderer.domElement.addEventListener('pointerup', event => {
  if (transform.axis || !pointerDown || Math.hypot(event.clientX - pointerDown[0], event.clientY - pointerDown[1]) > 4 || event.button !== 0) return;
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.set((event.clientX - bounds.left) / bounds.width * 2 - 1, -(event.clientY - bounds.top) / bounds.height * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(world.children, true).filter(hit => hit.object.userData.entry && isWorldVisible(hit.object));
  if (event.altKey && !sim) {
    const hit=hits.find(h=>h.object.userData.entry.group==='meshes' && Number.isInteger(h.faceIndex));
    if(hit) {
      const entry=hit.object.userData.entry, object=entry.object, state=meshToolState(object);
      state.face=hit.faceIndex;
      const p=hit.object.worldToLocal(hit.point.clone()), face=object.triangles[state.face];
      state.vertex=face.reduce((a,b)=>p.distanceToSquared(vec(object.vertices[a]))<=p.distanceToSquared(vec(object.vertices[b]))?a:b);
      inspectorOpen.add('Mesh modeling'); select(entry); return;
    }
  }
  select(hits[0]?.object.userData.entry || null);
});
window.addEventListener('keydown', event => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
  if (event.code === 'Escape' && sim) { stopSimulation(); return; }
  if (sim && ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight', 'KeyE', 'KeyQ', 'KeyX', 'KeyR', 'KeyF'].includes(event.code)) { event.preventDefault(); keys.add(event.code); }
  if ((event.ctrlKey || event.metaKey) && event.code === 'KeyS') { event.preventDefault(); save().catch(error => notify(error.message, true)); }
  if (event.code === 'KeyF' && !sim) focusSelection();
  if (event.code === 'KeyG' && selected && !sim) setTransformMode(transformMode === 'translate' ? null : 'translate');
  if (event.code === 'KeyR' && selected && !sim && ['platforms', 'meshes', 'hazards', 'gravity_fields'].includes(selected.group)) setTransformMode(transformMode === 'rotate' ? null : 'rotate');
});
window.addEventListener('keyup', event => keys.delete(event.code));
window.addEventListener('blur', () => keys.clear());
window.addEventListener('beforeunload', event => { if (dirty) event.preventDefault(); });
const resize = new ResizeObserver(() => { const host = $('canvas-host'); camera.aspect = host.clientWidth / host.clientHeight; camera.updateProjectionMatrix(); renderer.setSize(host.clientWidth, host.clientHeight); });
resize.observe($('canvas-host'));

function render(now) {
  const dt = Math.min(clock.getDelta(), .1);
  if (animate && !sim) elapsed += dt;
  if (level) animateObjects(sim?.time ?? elapsed);
  if (sim) { stepSimulation(now); updateAvatarPresentation(now); }
  controls.update(); renderer.render(scene, camera);
  requestAnimationFrame(render);
}
requestAnimationFrame(render);

try {
  const data = await api('/api/levels');
  for (const item of data.levels) { const option = document.createElement('option'); option.value = item.file; option.textContent = item.name; $('level-select').append(option); }
  if (data.levels.length) {
    const requested = new URLSearchParams(location.search).get('level');
    await loadLevel(data.levels.find(item => item.file === requested)?.file || data.levels[0].file);
    $('level-select').disabled = false;
  }
  else { $('level-title').textContent = 'No levels found'; notify('Use Open JSON or add files to levels/.', true, 10000); }
} catch (error) { notify(`Failed to load: ${error.message}`, true, 10000); }
