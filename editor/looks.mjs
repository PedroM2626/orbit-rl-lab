// Visual "looks" for the editor: a render STYLE (how much work a frame costs) and a
// VIEW MODE (what the frame shows). Pure data and helpers, shared with the tests.
//
//   headless  nothing is drawn; the simulator runs as fast as the server allows.
//   training  flat unlit colours, no outlines/shadows/effects, reduced resolution.
//   standard  the classic editor look: lit materials, outlines, simple effects.
//   detailed  textures, shadows, sky, particles, glow and richer animation. It needs
//             no download; the optional visual pack only upgrades its textures.
export const STYLES = {
  headless: {
    id: 'headless', label: 'Headless', cost: 0, draw: false, flat: false, edges: false, shadows: false, textures: false,
    effects: false, particles: false, glow: false, sky: 'none', fog: false, renderScale: 0.25, pixelRatio: 1, fpsCap: 0,
    animations: 'none', avatar: 'hidden', defaultSpeed: 'max',
    summary: 'Draws nothing. The simulator runs flat out, like a headless training worker.'
  },
  training: {
    id: 'training', label: 'Training', cost: 1, draw: true, flat: true, edges: false, shadows: false, textures: false,
    effects: false, particles: false, glow: false, sky: 'plain', fog: false, renderScale: 0.75, pixelRatio: 1, fpsCap: 30,
    animations: 'none', avatar: 'capsule', defaultSpeed: null,
    summary: 'Flat colours, no outlines, shadows or effects, 75% resolution, 30 fps. Cheapest way to watch.'
  },
  standard: {
    id: 'standard', label: 'Standard', cost: 2, draw: true, flat: false, edges: true, shadows: false, textures: false,
    effects: true, particles: false, glow: false, sky: 'gradient', fog: true, renderScale: 1, pixelRatio: 2, fpsCap: 0,
    animations: 'basic', avatar: 'full', defaultSpeed: null,
    summary: 'Lit materials, outlines, simulator effects and character animation.'
  },
  detailed: {
    id: 'detailed', label: 'Detailed', cost: 4, draw: true, flat: false, edges: false, shadows: true, textures: true,
    effects: true, particles: true, glow: true, sky: 'sky', fog: true, renderScale: 1, pixelRatio: 2, fpsCap: 0,
    animations: 'full', avatar: 'full', defaultSpeed: null,
    summary: 'Textures, soft shadows, sky lighting, particles, glow and squash-and-stretch animation.'
  }
};
export const STYLE_ORDER = ['headless', 'training', 'standard', 'detailed'];

export const VIEW_MODES = {
  shaded: { id: 'shaded', label: 'Shaded', hint: 'Materials as the selected style draws them.' },
  unlit: { id: 'unlit', label: 'Unlit', hint: 'Flat colours without lighting.' },
  wireframe: { id: 'wireframe', label: 'Wireframe', hint: 'Triangle edges only.' },
  xray: { id: 'xray', label: 'X-ray', hint: 'Translucent solids, see through walls.' },
  collision: { id: 'collision', label: 'Collision', hint: 'What the physics sees: floors green, slopes yellow, walls orange, ceilings blue, hazards red.' },
  normals: { id: 'normals', label: 'Normals', hint: 'Surface normal as colour.' }
};
export const VIEW_ORDER = ['shaded', 'unlit', 'wireframe', 'xray', 'collision', 'normals'];

export const CAMERA_MODES = {
  free: { id: 'free', label: 'Free (orbit)' },
  follow: { id: 'follow', label: 'Follow (3rd person)' },
  topdown: { id: 'topdown', label: 'Top-down' },
  first: { id: 'first', label: 'First person' }
};
export const CAMERA_ORDER = ['free', 'follow', 'topdown', 'first'];

export const OVERLAYS = {
  grid: { label: 'Grid', default: true },
  gravity: { label: 'Gravity fields', default: false },
  volumes: { label: 'Invisible volumes', default: false },
  signals: { label: 'Signal & switch links', default: false },
  hazardPaths: { label: 'Hazard paths', default: true },
  trail: { label: 'Agent trail', default: false },
  sensors: { label: 'Ray sensors', default: false },
  stats: { label: 'Render stats', default: false }
};

export const ENV_THEMES = {
  auto: { id: 'auto', label: 'Auto (match stage)' },
  day: { id: 'day', label: 'Day (bright sky)' },
  space: { id: 'space', label: 'Space (cosmic stars)' },
  lava: { id: 'lava', label: 'Lava (Center / volcano)' }
};
export const ENV_THEME_ORDER = ['auto', 'day', 'space', 'lava'];

// Picks an appropriate lighting/sky theme from level metadata when set to 'auto'.
export function resolveTheme(themeId, level = null) {
  if (themeId && themeId !== 'auto' && ENV_THEMES[themeId]) return themeId;
  if (!level) return 'day';
  const name = `${level.id || ''} ${level.name || ''}`.toLowerCase();
  const hasLavaHazard = (level.hazards || []).some(h => h.kind === 'lava_prominence' || h.kind === 'flame_jet');
  if (hasLavaHazard || /center_of_the_universe|lava|volcano|melty|freezeflame/.test(name)) return 'lava';
  const hasSpaceSky = (level.source_objects || []).some(o => /GalaxySky/i.test(String(o.class || o.name || '')));
  if (level.physics_profile === 'galaxy' || hasSpaceSky) return 'space';
  return 'day';
}

export const resolveStyle = id => STYLES[id] || STYLES.standard;
export const resolveView = id => VIEW_MODES[id] || VIEW_MODES.shaded;
export const resolveCamera = id => CAMERA_MODES[id] || CAMERA_MODES.free;

// Material names known to the visual pack; anything else uses `default`.
export const PACK_MATERIALS = ['stone', 'metal', 'wood', 'clock', 'clockwork', 'copper', 'gold', 'candy', 'cake', 'chocolate', 'cookie', 'moon', 'lava_rock', 'ice', 'lava', 'grass', 'default'];
export const materialKind = object => PACK_MATERIALS.includes(object?.material) ? object.material : 'default';

// Triangle floor/wall/ceiling class from the world-space normal's up component.
export function slopeClass(normalY) {
  if (normalY >= 0.707) return 'floor';
  if (normalY >= 0.3) return 'slope';
  if (normalY > -0.3) return 'wall';
  return 'ceiling';
}
export const COLLISION_COLORS = { floor: 0x4fc77d, slope: 0xe3cf4d, wall: 0xf0904a, ceiling: 0x5aa0ee, hazard: 0xe8505a, trigger: 0xb48cf0 };

// Effective settings for a style given user toggles; keeps UI and renderer in agreement.
export function renderPlan(styleId, { devicePixelRatio = 1, packInstalled = false, quality = 1 } = {}) {
  const style = resolveStyle(styleId);
  return {
    style,
    pixelRatio: Math.min(devicePixelRatio, style.pixelRatio) * style.renderScale * Math.min(1, Math.max(0.25, quality)),
    shadowMapSize: style.shadows ? (quality >= 1 ? 2048 : 1024) : 0,
    texturesFromPack: style.textures && packInstalled,
    frameIntervalMs: style.fpsCap ? 1000 / style.fpsCap : 0
  };
}
