// Three.js side of the editor's looks: material swapping per style/view mode,
// triplanar textured materials (optional pack, procedural fallback), sky and
// lighting, shadows, particles, trail and sensor overlays. Nothing here changes
// level data or simulation state; it only decides how a frame is drawn.
import * as THREE from './vendor/three.module.min.js';
import { COLLISION_COLORS, STYLES, VIEW_MODES, materialKind, renderPlan, resolveStyle, resolveTheme, resolveView } from './looks.mjs';

const PACK_URL = '/visual_pack/';
const HELPER_GROUPS = new Set(['gravity_fields', 'waypoints', 'switches']);

const TRIPLANAR_FRAGMENT_HEADER = /* glsl */ `
uniform sampler2D tAlbedo; uniform sampler2D tNormal; uniform float uTile; uniform float uBump;
varying vec3 vWPos; varying vec3 vWNor; varying mat3 vToView;
vec3 triBlend(vec3 n) { vec3 w = pow(abs(n), vec3(4.0)); return w / (w.x + w.y + w.z + 1e-4); }
float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float vnoise(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}`;

// A MeshStandardMaterial whose albedo and normal come from object-space triplanar
// projection, so imported triangle meshes without UVs tile consistently. Without
// textures it adds procedural noise and a faint metre grid, so Detailed still reads
// as textured when the visual pack is not installed.
export function triplanarMaterial({ color = 0xffffff, roughness = 0.7, metalness = 0, emissive = null, textures = null, tile = 3, side = THREE.FrontSide }) {
  const material = new THREE.MeshStandardMaterial({ color: textures ? 0xffffff : color, roughness, metalness, side });
  if (emissive) { material.emissive = new THREE.Color(emissive); material.emissiveIntensity = 0.5; }
  material.userData.triplanar = true;
  material.customProgramCacheKey = () => `triplanar-${textures ? 'tex' : 'noise'}`;
  material.onBeforeCompile = shader => {
    shader.uniforms.tAlbedo = { value: textures?.albedo || null };
    shader.uniforms.tNormal = { value: textures?.normal || null };
    shader.uniforms.uTile = { value: 1 / tile };
    shader.uniforms.uBump = { value: 1 };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vWPos; varying vec3 vWNor; varying mat3 vToView;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvWPos = position; vWNor = normal; vToView = normalMatrix;');
    const albedo = textures ? /* glsl */ `
      vec3 tw = triBlend(normalize(vWNor));
      vec2 uvx = vWPos.zy * uTile, uvy = vWPos.xz * uTile, uvz = vWPos.xy * uTile;
      vec3 tex = texture2D(tAlbedo, uvx).rgb * tw.x + texture2D(tAlbedo, uvy).rgb * tw.y + texture2D(tAlbedo, uvz).rgb * tw.z;
      diffuseColor.rgb *= tex;` : /* glsl */ `
      float grain = 0.55 * vnoise(vWPos * 1.7) + 0.3 * vnoise(vWPos * 5.3) + 0.15 * vnoise(vWPos * 17.0);
      vec3 gp = abs(fract(vWPos + 0.5) - 0.5);
      vec3 gb = triBlend(normalize(vWNor));
      float line = 1.0 - smoothstep(0.0, 0.025, min(min(gp.x + gb.x, gp.y + gb.y), gp.z + gb.z) );
      diffuseColor.rgb *= (0.8 + 0.4 * grain) * (1.0 - 0.07 * line);`;
    const normal = textures ? /* glsl */ `
      {
        vec3 wn = normalize(vWNor);
        #ifdef DOUBLE_SIDED
          wn *= faceDirection;
        #endif
        vec3 bw = triBlend(wn);
        vec3 tx = texture2D(tNormal, vWPos.zy * uTile).xyz * 2.0 - 1.0;
        vec3 ty = texture2D(tNormal, vWPos.xz * uTile).xyz * 2.0 - 1.0;
        vec3 tz = texture2D(tNormal, vWPos.xy * uTile).xyz * 2.0 - 1.0;
        tx = vec3(tx.xy + wn.zy, abs(tx.z) * wn.x);
        ty = vec3(ty.xy + wn.xz, abs(ty.z) * wn.y);
        tz = vec3(tz.xy + wn.xy, abs(tz.z) * wn.z);
        vec3 worldNormal = normalize(tx.zyx * bw.x + ty.xzy * bw.y + tz.xyz * bw.z);
        normal = normalize(vToView * worldNormal);
      }` : '';
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\n' + TRIPLANAR_FRAGMENT_HEADER)
      .replace('#include <map_fragment>', albedo)
      .replace('#include <normal_fragment_maps>', normal);
  };
  return material;
}

const collisionVertex = /* glsl */ `varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;
const collisionFragment = /* glsl */ `
  varying vec3 vW; uniform vec3 cFloor; uniform vec3 cSlope; uniform vec3 cWall; uniform vec3 cCeil;
  void main(){
    vec3 n = normalize(cross(dFdx(vW), dFdy(vW)));
    if (!gl_FrontFacing) n = -n;
    vec3 c = n.y >= 0.707 ? cFloor : n.y >= 0.3 ? cSlope : n.y > -0.3 ? cWall : cCeil;
    float shade = 0.62 + 0.38 * abs(dot(n, normalize(vec3(0.4, 0.8, 0.3))));
    gl_FragColor = vec4(c * shade, 1.0);
    #include <colorspace_fragment>
  }`;

function collisionMaterial() {
  const color = hex => new THREE.Color(hex);
  return new THREE.ShaderMaterial({
    vertexShader: collisionVertex, fragmentShader: collisionFragment, side: THREE.DoubleSide,
    uniforms: { cFloor: { value: color(COLLISION_COLORS.floor) }, cSlope: { value: color(COLLISION_COLORS.slope) }, cWall: { value: color(COLLISION_COLORS.wall) }, cCeil: { value: color(COLLISION_COLORS.ceiling) } }
  });
}

function canvasTexture(size, draw, colorSpace = THREE.SRGBColorSpace) {
  const canvas = document.createElement('canvas'); canvas.width = canvas.height = size;
  draw(canvas.getContext('2d'), size);
  const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = colorSpace; return texture;
}

class ParticlePool {
  constructor(scene, texture, { size, additive, max }) {
    this.max = max; this.cursor = 0;
    this.position = new Float32Array(max * 3); this.color = new Float32Array(max * 3); this.base = new Float32Array(max * 3);
    this.velocity = new Float32Array(max * 3); this.life = new Float32Array(max); this.ttl = new Float32Array(max);
    this.position.fill(1e6);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(this.position, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('color', new THREE.BufferAttribute(this.color, 3).setUsage(THREE.DynamicDrawUsage));
    this.points = new THREE.Points(geometry, new THREE.PointsMaterial({ size, map: texture, vertexColors: true, transparent: true, depthWrite: false, sizeAttenuation: true, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending }));
    this.points.frustumCulled = false; this.points.renderOrder = 30;
    scene.add(this.points);
    this.gravity = new THREE.Vector3(0, -9, 0);
  }
  emit(center, count, { color = 0xffffff, speed = 3, up = null, lift = 0.5, life = 0.7, spread = 0.2 } = {}) {
    const tint = new THREE.Color(color);
    for (let n = 0; n < count; n++) {
      const i = this.cursor; this.cursor = (this.cursor + 1) % this.max;
      const direction = new THREE.Vector3(Math.random() * 2 - 1, Math.random() * 2 - 1, Math.random() * 2 - 1).normalize();
      if (up) direction.addScaledVector(up, lift * 2).normalize();
      const v = speed * (0.35 + Math.random() * 0.65);
      this.position.set([center.x + direction.x * spread * Math.random(), center.y + direction.y * spread * Math.random(), center.z + direction.z * spread * Math.random()], i * 3);
      this.velocity.set([direction.x * v, direction.y * v, direction.z * v], i * 3);
      this.base.set([tint.r, tint.g, tint.b], i * 3);
      this.ttl[i] = life * (0.6 + Math.random() * 0.6); this.life[i] = this.ttl[i];
    }
  }
  update(dt) {
    let any = false;
    for (let i = 0; i < this.max; i++) {
      if (this.life[i] <= 0) continue;
      any = true;
      this.life[i] -= dt;
      const k = i * 3;
      if (this.life[i] <= 0) { this.position[k] = this.position[k + 1] = this.position[k + 2] = 1e6; continue; }
      this.velocity[k] += this.gravity.x * dt; this.velocity[k + 1] += this.gravity.y * dt; this.velocity[k + 2] += this.gravity.z * dt;
      this.position[k] += this.velocity[k] * dt; this.position[k + 1] += this.velocity[k + 1] * dt; this.position[k + 2] += this.velocity[k + 2] * dt;
      const fade = Math.min(1, this.life[i] / this.ttl[i] * 1.6);
      this.color[k] = this.base[k] * fade; this.color[k + 1] = this.base[k + 1] * fade; this.color[k + 2] = this.base[k + 2] * fade;
    }
    if (any) { this.points.geometry.attributes.position.needsUpdate = true; this.points.geometry.attributes.color.needsUpdate = true; }
  }
  clear() { this.life.fill(0); this.position.fill(1e6); this.points.geometry.attributes.position.needsUpdate = true; }
  dispose() { this.points.removeFromParent(); this.points.geometry.dispose(); this.points.material.dispose(); }
}

export class Look {
  constructor({ scene, renderer, camera, ambient, sun, fill }) {
    Object.assign(this, { scene, renderer, camera, ambient, sun, fill });
    this.style = STYLES.standard; this.view = VIEW_MODES.shaded; this.quality = 1;
    this.themeId = 'auto'; this.activeTheme = 'day'; this.levelRef = null;
    this.pack = { installed: false }; this.manifest = null; this.textureSets = new Map(); this.cache = new Map();
    this.skyTexture = null; this.skyTextures = new Map(); this.environmentTexture = null; this.particles = null; this.waterNormal = null;
    this.defaults = { ambient: ambient.intensity, sun: sun.intensity, fill: fill.intensity, fog: scene.fog, exposure: renderer.toneMappingExposure };
    this.trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffd479, transparent: true, opacity: 0.85 }));
    this.trail.frustumCulled = false; this.trail.visible = false; this.trailPoints = []; scene.add(this.trail);
    this.sensors = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9 }));
    this.sensors.frustumCulled = false; this.sensors.visible = false; scene.add(this.sensors);
    this.lastObserved = null;
  }

  // ---- visual pack ---------------------------------------------------------------
  async loadPack() {
    try {
      const status = await (await fetch('/api/visual')).json();
      this.pack = status;
      this.manifest = status.installed ? await (await fetch(`${PACK_URL}manifest.json`)).json() : null;
    } catch { this.pack = { installed: false }; this.manifest = null; }
    this.textureSets.clear(); this.waterNormal = null; this.skyTexture = null;
    this.clearCache();
    return this.pack;
  }
  get packReady() { return Boolean(this.manifest?.materials); }
  loadTexture(path, srgb) {
    const texture = new THREE.TextureLoader().load(PACK_URL + path);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    texture.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    return texture;
  }
  textureSet(kind) {
    if (!this.packReady) return null;
    const entry = this.manifest.materials[kind] || this.manifest.materials.default;
    if (!entry) return null;
    if (!this.textureSets.has(kind)) this.textureSets.set(kind, { albedo: this.loadTexture(entry.albedo, true), normal: this.loadTexture(entry.normal, false), entry });
    return this.textureSets.get(kind);
  }
  clearCache() { for (const material of this.cache.values()) material.dispose(); this.cache.clear(); }
  cached(key, make) { if (!this.cache.has(key)) this.cache.set(key, make()); return this.cache.get(key); }

  // ---- settings ------------------------------------------------------------------
  wantsEdges() { return (this.style.edges && !['collision', 'normals', 'wireframe'].includes(this.view.id)) || this.view.id === 'xray'; }
  plan() { return renderPlan(this.style.id, { devicePixelRatio: window.devicePixelRatio || 1, packInstalled: this.packReady, quality: this.quality }); }

  setStyle(id) { this.style = resolveStyle(id); this.clearCache(); this.applyEnvironment(); }
  setView(id) { this.view = resolveView(id); this.clearCache(); }
  setQuality(value) { this.quality = value; }
  setTheme(id, level = this.levelRef) {
    this.themeId = id || 'auto';
    this.levelRef = level || this.levelRef;
    this.activeTheme = resolveTheme(this.themeId, this.levelRef);
    this.applyEnvironment();
  }

  applyEnvironment() {
    const { renderer, scene, style } = this;
    const plan = this.plan();
    const theme = resolveTheme(this.themeId, this.levelRef);
    this.activeTheme = theme;
    renderer.setPixelRatio(plan.pixelRatio);
    renderer.shadowMap.enabled = style.shadows;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.sun.castShadow = style.shadows;
    if (style.shadows) { this.sun.shadow.mapSize.set(plan.shadowMapSize, plan.shadowMapSize); this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.04; this.sun.shadow.map?.dispose(); this.sun.shadow.map = null; }
    renderer.toneMapping = style.id === 'detailed' ? THREE.ACESFilmicToneMapping : THREE.NoToneMapping;
    renderer.toneMappingExposure = style.id === 'detailed' ? (theme === 'lava' ? 1.15 : theme === 'space' ? 1.12 : 1.05) : this.defaults.exposure;
    const detailed = style.id === 'detailed';
    if (theme === 'lava') {
      this.ambient.color.setHex(0xffc79e); this.ambient.groundColor.setHex(0x4a1608);
      this.ambient.intensity = detailed ? 1.25 : 2.1;
      this.sun.color.setHex(0xffd2a6); this.sun.intensity = detailed ? 2.6 : 2.9;
      this.fill.color.setHex(0xff5e28); this.fill.intensity = detailed ? 1.6 : 1.3;
    } else if (theme === 'space') {
      this.ambient.color.setHex(0x9bc8ff); this.ambient.groundColor.setHex(0x131b35);
      this.ambient.intensity = detailed ? 1.15 : 2.2;
      this.sun.color.setHex(0xdde8ff); this.sun.intensity = detailed ? 2.5 : 2.9;
      this.fill.color.setHex(0x6388ff); this.fill.intensity = detailed ? 1.2 : 1.4;
    } else {
      this.ambient.color.setHex(0xd6edff); this.ambient.groundColor.setHex(0x192e39);
      this.ambient.intensity = detailed ? 1.5 : this.defaults.ambient;
      this.sun.color.setHex(0xffedcd); this.sun.intensity = detailed ? 3.2 : this.defaults.sun;
      this.fill.color.setHex(0x83b9ff); this.fill.intensity = detailed ? 0.9 : this.defaults.fill;
    }
    scene.fog = style.fog ? this.defaults.fog : null;
    if (scene.fog) scene.fog.color.setHex(theme === 'lava' ? 0x220d08 : theme === 'space' ? 0x060b18 : 0x0b121c);
    if (style.sky === 'sky' || (style.sky === 'gradient' && theme !== 'day')) this.applySky(theme);
    else {
      scene.background = null; scene.environment = null;
      renderer.setClearColor(style.sky === 'plain' ? 0x0b121c : (theme === 'lava' ? 0x160705 : theme === 'space' ? 0x040712 : 0x09111e), 1);
    }
    if (style.particles) this.ensureParticles(); else this.particles?.forEach(pool => pool.clear());
    for (const pool of this.particles || []) pool.points.visible = style.particles;
  }

  applySky(theme = this.activeTheme) {
    const { scene, renderer } = this;
    const finish = texture => {
      texture.mapping = THREE.EquirectangularReflectionMapping; texture.colorSpace = THREE.SRGBColorSpace;
      this.skyTextures.set(theme, texture);
      if (theme === 'day') this.skyTexture = texture;
      const generator = new THREE.PMREMGenerator(renderer);
      this.environmentTexture?.dispose();
      this.environmentTexture = generator.fromEquirectangular(texture).texture; generator.dispose();
      if (this.activeTheme !== theme) return;
      scene.background = texture;
      if (this.style.sky === 'sky') { scene.environment = this.environmentTexture; scene.environmentIntensity = theme === 'day' ? 0.7 : 0.85; }
      if (scene.fog) scene.fog.color.setHex(theme === 'lava' ? 0x2a1009 : theme === 'space' ? 0x070d1e : 0xbcd9ee);
    };
    if (this.skyTextures.has(theme)) return finish(this.skyTextures.get(theme));
    if (theme === 'space' || theme === 'lava') {
      return finish(canvasTexture(512, (g, size) => {
        const gradient = g.createLinearGradient(0, 0, 0, size);
        if (theme === 'lava') {
          gradient.addColorStop(0, '#070510'); gradient.addColorStop(0.32, '#1d0d1c');
          gradient.addColorStop(0.54, '#4c160c'); gradient.addColorStop(0.66, '#a33210');
          gradient.addColorStop(0.85, '#3b1008'); gradient.addColorStop(1, '#180502');
        } else {
          gradient.addColorStop(0, '#02040d'); gradient.addColorStop(0.45, '#071128');
          gradient.addColorStop(0.65, '#0d1a3a'); gradient.addColorStop(1, '#04060f');
        }
        g.fillStyle = gradient; g.fillRect(0, 0, size, size);
        const nebColors = theme === 'lava' ? ['rgba(255,95,30,.12)', 'rgba(190,40,90,.08)'] : ['rgba(65,135,255,.14)', 'rgba(145,70,240,.11)', 'rgba(50,210,230,.08)'];
        for (let i = 0; i < 6; i++) {
          const cx = ((i * 97 + 41) % size), cy = ((i * 73 + 53) % (size * 0.55));
          const rad = 70 + (i % 3) * 45;
          const rg = g.createRadialGradient(cx, cy, 4, cx, cy, rad);
          rg.addColorStop(0, nebColors[i % nebColors.length]); rg.addColorStop(1, 'rgba(0,0,0,0)');
          g.fillStyle = rg; g.fillRect(0, 0, size, size);
        }
        let seed = theme === 'lava' ? 1337 : 4242;
        const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
        const starCount = theme === 'lava' ? 180 : 380;
        for (let i = 0; i < starCount; i++) {
          const x = rand() * size, y = rand() * (theme === 'lava' ? size * 0.52 : size);
          const r = 0.5 + rand() * 1.4, a = 0.4 + rand() * 0.6;
          g.fillStyle = i % 9 === 0 ? `rgba(180,220,255,${a})` : i % 13 === 0 ? `rgba(255,220,170,${a})` : `rgba(255,255,255,${a})`;
          g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
        }
      }));
    }
    if (this.packReady && this.manifest.sky?.day) {
      new THREE.TextureLoader().load(PACK_URL + this.manifest.sky.day, finish);
      scene.background = new THREE.Color(0x7fb4e6);
    } else finish(canvasTexture(512, (g, size) => {
      const gradient = g.createLinearGradient(0, 0, 0, size);
      gradient.addColorStop(0, '#2f6fc0'); gradient.addColorStop(0.45, '#9fd0ee'); gradient.addColorStop(0.5, '#cfe8f5'); gradient.addColorStop(0.52, '#6c7d86'); gradient.addColorStop(1, '#46535a');
      g.fillStyle = gradient; g.fillRect(0, 0, size, size);
      g.fillStyle = 'rgba(255,255,255,.85)'; for (let i = 0; i < 40; i++) { g.beginPath(); g.ellipse(Math.random() * size, size * (0.12 + Math.random() * 0.28), 30 + Math.random() * 60, 6 + Math.random() * 10, 0, 0, 7); g.fill(); }
    }));
  }

  // Frames the sun's shadow box around the level so shadows stay sharp at any size.
  trackShadows(position) {
    if (!position) {
      if (this.tracking && this.levelShadow) this.setShadowBounds(this.levelShadow.center, this.levelShadow.radius);
      this.tracking = false;
      return;
    }
    this.tracking = true;
    // Keep a close, texel-snapped shadow volume on large courses.
    const radius = 19;
    const step = 2 * radius / this.sun.shadow.mapSize.x;
    const center = position.clone().divideScalar(step).round().multiplyScalar(step);
    this.setShadowBounds(center, radius);
  }

  fitShadows(box) {
    if (!this.style.shadows || box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3()), radius = Math.max(8, box.getSize(new THREE.Vector3()).length() * 0.5);
    this.levelShadow = {center, radius};
    this.setShadowBounds(center, radius);
  }

  setShadowBounds(center, radius) {
    const camera = this.sun.shadow.camera;
    this.sun.target.position.copy(center); this.sun.target.updateMatrixWorld();
    this.sun.position.copy(center).add(new THREE.Vector3(0.45, 1, 0.55).normalize().multiplyScalar(radius * 1.5));
    Object.assign(camera, { left: -radius, right: radius, top: radius, bottom: -radius, near: 0.5, far: radius * 3.2 });
    camera.updateProjectionMatrix();
  }

  // ---- materials -----------------------------------------------------------------
  basic(color, { opacity = 1, wireframe = false, transparent = false } = {}) {
    return this.cached(`basic:${color}:${opacity}:${wireframe}`, () => new THREE.MeshBasicMaterial({ color, opacity, wireframe, transparent: transparent || opacity < 1, side: THREE.DoubleSide, depthWrite: opacity >= 1 }));
  }
  textured(kind, side, tint) {
    const sides = side === THREE.DoubleSide ? 'd' : 'f';
    // Without the pack the procedural surface modulates the object's own colour, so the key carries it.
    return this.cached(`tri:${kind}:${sides}:${this.packReady ? 'pack' : tint}`, () => {
      const set = this.textureSet(kind);
      const info = set?.entry;
      return triplanarMaterial({
        color: tint, roughness: info?.roughness ?? 0.72, metalness: info?.metalness ?? 0.05, emissive: info?.emissive || null,
        textures: set, tile: info?.tile_meters || 3, side
      });
    });
  }
  convert(base, entry) {
    const { group, object } = entry, view = this.view.id, style = this.style;
    const tint = base.color ? base.color.getHex() : 0x8aa0b4;
    if (view === 'wireframe') return this.basic(tint, { wireframe: true });
    if (view === 'normals') return this.cached('normals', () => new THREE.MeshNormalMaterial({ flatShading: true, side: THREE.DoubleSide }));
    if (view === 'collision') {
      if (group === 'platforms' || group === 'meshes') return this.cached('collision', collisionMaterial);
      if (group === 'hazards') return this.basic(COLLISION_COLORS.hazard, { opacity: 0.6 });
      if (['switches', 'waypoints', 'gravity_fields', 'launchers', 'gravity_roads', 'breakables'].includes(group)) return this.basic(COLLISION_COLORS.trigger, { opacity: 0.35 });
      return this.basic(tint, { opacity: 0.4 });
    }
    if (view === 'xray') return this.basic(tint, { opacity: 0.22 });
    if (view === 'unlit' || style.flat) return this.basic(tint, { opacity: base.transparent ? base.opacity : 1 });
    if (style.textures && (group === 'platforms' || group === 'meshes')) {
      const kind = materialKind(object);
      return this.textured(kind, base.side, tint);
    }
    if (style.textures && group === 'hazards' && /lava|fire/.test(object.kind || '')) return this.textured('lava', THREE.FrontSide, tint);
    return null;                                            // keep the original lit material
  }
  // Batch triangles by material, keeping a map for the mesh tool's face picker.
  terrainMaterials(child, object, base) {
    const groups = new Map();
    const triangle = new THREE.Triangle(), normal = new THREE.Vector3();
    const positions = child.geometry.getAttribute('position');
    for (let i = 0; i < object.triangles.length; i++) {
      const [a,b,c] = object.triangles[i];
      triangle.setFromAttributeAndIndices(positions, a, b, c).getNormal(normal);
      const label = object.surfaces?.[i] || '';
      const kind = /BURNING|LAVA/.test(label) ? 'lava' :
        normal.y > .62 ? materialKind({material:object.floor_material}) : 'stone';
      if (!groups.has(kind)) groups.set(kind, []);
      groups.get(kind).push(i);
    }
    const materials = [], indices = [], faces = [];
    for (const [kind, rows] of groups) {
      child.geometry.addGroup(indices.length, 3 * rows.length, materials.length);
      materials.push(this.textured(kind, base.side, base.color.getHex()));
      for (const index of rows) {
        indices.push(...object.triangles[index]);
        faces.push(index);
      }
    }
    child.geometry.setIndex(indices);
    child.userData.sourceFaces = faces;
    return materials;
  }

  // Applies the current style/view to a freshly built object node.
  decorate(node, entry) {
    const style = this.style, drawsEdges = this.wantsEdges(), collision = this.view.id === 'collision';
    node.traverse(child => {
      if (child.isLineSegments && child.geometry?.type === 'EdgesGeometry') child.visible = drawsEdges || (entry.group === 'meshes' && this.meshXray === true && !collision && this.view.id !== 'wireframe');
      if (!child.isMesh || !child.material || Array.isArray(child.material)) return;
      const base = child.material;
      if (!base.isMeshStandardMaterial) return;             // helper meshes (regions, markers) keep theirs
      const terrain = style.textures && this.view.id === 'shaded' && entry.group === 'meshes'
        && entry.object.floor_material && entry.object.triangles?.length;
      const next = terrain ? this.terrainMaterials(child, entry.object, base) : this.convert(base, entry);
      if (next) { child.material = next; base.dispose(); }
      const solid = ['platforms', 'meshes', 'enemies', 'collectibles', 'poles'].includes(entry.group) && !collision && this.view.id !== 'xray';
      child.castShadow = style.shadows && solid;
      child.receiveShadow = style.shadows && ['platforms', 'meshes', 'hazards'].includes(entry.group);
    });
    if (style.glow && !collision && ['collectibles', 'waypoints', 'launchers', 'refills', 'hearts'].includes(entry.group)) this.addGlow(node, entry);
  }
  glowSprite(color = 0x70e8ff, radius = 4, opacity = 0.5) {
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.sprite('glow'), color, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity }));
    sprite.scale.setScalar(radius); sprite.userData.glow = true; sprite.renderOrder = 25; sprite.raycast = () => {};
    return sprite;
  }
  addGlow(node, entry) {
    const radius = Math.max(0.35, entry.object.radius || 0.4) * 3.2;
    const colors = { red_coin: 0xff6b5e, purple_coin: 0xb88cf5, blue_coin: 0x58aaff, star: 0xffe27a, grand_star: 0xffe27a, waypoint: 0xb59cf5 };
    const kind = entry.group === 'waypoints' ? 'waypoint' : entry.object.kind;
    node.add(this.glowSprite(colors[kind] || 0xffd978, radius, 0.55));
  }
  waterSurface(geometry) {
    const style = this.style;
    if (this.view.id === 'wireframe') return new THREE.Mesh(geometry, this.basic(0x3aa0ff, { wireframe: true }));
    if (!style.textures) return new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0x3aa0ff, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
    if (!this.waterNormal && this.packReady && this.manifest.water?.normal) this.waterNormal = this.loadTexture(this.manifest.water.normal, false);
    const material = new THREE.MeshStandardMaterial({ color: 0x2a8fdc, roughness: 0.08, metalness: 0.1, transparent: true, opacity: 0.62, side: THREE.DoubleSide, depthWrite: false, normalMap: this.waterNormal || null });
    if (this.waterNormal) material.normalScale.set(0.5, 0.5);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.userData.waterNormal = true;
    return mesh;
  }

  // ---- sprites & particles ---------------------------------------------------------
  sprite(kind) {
    this.sprites ||= new Map();
    if (this.sprites.has(kind)) return this.sprites.get(kind);
    const tiles = this.manifest?.sprites;
    const texture = canvasTexture(128, (g, size) => {
      const radial = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
      radial.addColorStop(0, 'rgba(255,255,255,1)'); radial.addColorStop(kind === 'smoke' ? 0.6 : 0.35, `rgba(255,255,255,${kind === 'smoke' ? 0.5 : 0.35})`); radial.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = radial; g.fillRect(0, 0, size, size);
    });
    this.sprites.set(kind, texture);
    if (tiles?.file) {
      const index = tiles.tiles.indexOf(kind);
      if (index >= 0) {
        const image = new Image();
        image.onload = () => {
          const size = image.width / tiles.grid, canvas = document.createElement('canvas'); canvas.width = canvas.height = size;
          canvas.getContext('2d').drawImage(image, (index % tiles.grid) * size, Math.floor(index / tiles.grid) * size, size, size, 0, 0, size, size);
          texture.image = canvas; texture.needsUpdate = true;
        };
        image.src = PACK_URL + tiles.file;
      }
    }
    return texture;
  }
  ensureParticles() {
    if (this.particles) return;
    this.particles = [
      new ParticlePool(this.scene, this.sprite('glow'), { size: 0.5, additive: true, max: 600 }),
      new ParticlePool(this.scene, this.sprite('smoke'), { size: 0.7, additive: false, max: 300 })
    ];
  }
  // Turns state changes into particle bursts. `context.positionOf(id)` returns a world position.
  observe(prev, next, context) {
    if (!this.style.particles || !next || !this.particles) return;
    const [sparks, dust] = this.particles;
    const up = new THREE.Vector3(...(next.up || [0, 1, 0])).normalize();
    const feet = new THREE.Vector3(...next.position).addScaledVector(up, -0.5);
    sparks.gravity.copy(up).multiplyScalar(-3); dust.gravity.copy(up).multiplyScalar(-4);
    if (prev) {
      const before = new Set(prev.collected || []);
      for (const id of next.collected || []) if (!before.has(id)) {
        const at = context.positionOf?.(id) || new THREE.Vector3(...next.position), kind = context.kindOf?.(id) || '';
        sparks.emit(at, /star/.test(kind) ? 60 : 18, { color: /star/.test(kind) ? 0xffe27a : /red/.test(kind) ? 0xff7a6b : /purple/.test(kind) ? 0xb88cf5 : /blue/.test(kind) ? 0x6db7ff : 0xffd978, speed: /star/.test(kind) ? 6 : 3.5, life: 0.9, lift: 0.3 });
      }
      const gone = new Set(prev.defeated || []);
      for (const id of next.defeated || []) if (!gone.has(id)) {
        const at = context.positionOf?.(id) || feet;
        dust.emit(at, 14, { color: 0xd8cfc3, speed: 2.8, life: 0.8, up }); sparks.emit(at, 10, { color: 0xffe0a8, speed: 4, life: 0.5 });
      }
      const gv = v => (v?.velocity || [0, 0, 0]).reduce((s, x, i) => s + x * up.toArray()[i], 0);
      if (!prev.grounded && next.grounded) dust.emit(feet, Math.min(24, 6 + Math.abs(gv(prev)) | 0), { color: 0xcfc6b8, speed: 1.8, life: 0.55, up, lift: 0.8 });
      if (prev.grounded && !next.grounded && gv(next) > 2) dust.emit(feet, 6, { color: 0xcfc6b8, speed: 1.2, life: 0.4, up });
      if (next.health < prev.health) sparks.emit(feet.clone().addScaledVector(up, 0.6), 22, { color: 0xff5a4a, speed: 4, life: 0.6 });
      if (!prev.terminated && next.terminated) sparks.emit(feet.clone().addScaledVector(up, 0.6), 60, { color: 0xff4a3a, speed: 7, life: 1.1 });
      if (!prev.in_water && next.in_water) dust.emit(feet, 18, { color: 0x9ad8ff, speed: 3, life: 0.7, up, lift: 1 });
    }
  }
  update(dt) { if (this.style.particles) for (const pool of this.particles || []) pool.update(dt); }
  clearEffects() { this.particles?.forEach(pool => pool.clear()); this.trailPoints.length = 0; this.trail.visible = false; this.sensors.visible = false; }

  // ---- overlays ----------------------------------------------------------------------
  pushTrail(position, enabled) {
    this.trail.visible = enabled && this.trailPoints.length > 1;
    if (!enabled) { this.trailPoints.length = 0; return; }
    const last = this.trailPoints.at(-1), point = new THREE.Vector3(...position);
    if (last && last.distanceToSquared(point) < 0.0025) return;
    if (last && last.distanceToSquared(point) > 2500) this.trailPoints.length = 0;       // respawn teleport
    this.trailPoints.push(point);
    if (this.trailPoints.length > 600) this.trailPoints.shift();
    this.trail.geometry.setFromPoints(this.trailPoints);
    this.trail.visible = this.trailPoints.length > 1;
  }
  setSensors(origin, directions, distances, range) {
    if (!origin) { this.sensors.visible = false; return; }
    const positions = [], colors = [], color = new THREE.Color();
    directions.forEach((direction, i) => {
      const hit = distances[i] < range;
      const length = hit ? distances[i] : range;
      positions.push(...origin, origin[0] + direction[0] * length, origin[1] + direction[1] * length, origin[2] + direction[2] * length);
      color.setHSL(hit ? 0.02 + 0.3 * (distances[i] / range) : 0.55, 0.9, hit ? 0.55 : 0.35);
      colors.push(color.r, color.g, color.b, color.r, color.g, color.b);
    });
    this.sensors.geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    this.sensors.geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    this.sensors.visible = true;
  }
  // Time-based surface animation (water ripples, lava glow) for the Detailed style.
  animateSurfaces(world, time) {
    if (!this.style.textures) return;
    if (this.waterNormal) this.waterNormal.offset.set(time * 0.02, time * 0.013);
    for (const material of this.cache.values()) if (material.emissive && material.userData.triplanar && material.emissiveIntensity) material.emissiveIntensity = 0.45 + 0.2 * Math.sin(time * 2.1);
  }
}
