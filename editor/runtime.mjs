// Runtime presentation and recording helpers shared by the editor and its tests.
export const characterChoices = profile => profile === 'mario64_ds' ? ['mario', 'luigi', 'wario', 'yoshi'] : profile === 'galaxy' ? ['mario', 'luigi'] : ['mario'];
export const powerupItems = {
  mario64: ['wing_cap', 'metal_cap', 'vanish_cap'],
  mario64_ds: ['power_flower', 'feather_flower', 'wing_cap', 'mega_mushroom', 'cap_mario', 'cap_luigi', 'cap_wario'],
  galaxy: ['fire_flower', 'bee_mushroom', 'boo_mushroom', 'spring_mushroom', 'ice_flower', 'rainbow_star', 'red_star', 'rock_mushroom', 'spin_drill', 'dash_pepper', 'blimp_fruit', 'bulb_berry'],
  sunshine: []
};
// Heading is in the same gravity-tangent basis as native stick controls. No
// world-Y assumption: X is projected onto the tangent plane (Z near an X pole).
export function facingHeading(state) {
  const up = state.up || [0, 1, 0], f = state.facing || [0, 0, 1];
  const reference = Math.abs(up[0]) < .95 ? [1, 0, 0] : [0, 0, 1];
  const dot = reference.reduce((v, x, i) => v + x * up[i], 0);
  const right = reference.map((x, i) => x - up[i] * dot);
  const length = Math.hypot(...right) || 1;
  for (let i = 0; i < 3; ++i) right[i] /= length;
  const forward = [right[1]*up[2]-right[2]*up[1], right[2]*up[0]-right[0]*up[2], right[0]*up[1]-right[1]*up[0]];
  const r = f.reduce((s, x, i) => s + x * right[i], 0), z = f.reduce((s, x, i) => s + x * forward[i], 0);
  return ((Math.atan2(r, z) * 180 / Math.PI) % 360 + 360) % 360;
}
export function avatarPose(state, enabled = true, time = state.time || 0) {
  if (!enabled) return {left: 0, right: 0, lean: 0, bob: 0};
  const up = state.up || [0, 1, 0], velocity = state.velocity || [0, 0, 0];
  const vertical = velocity.reduce((s, x, i) => s + x * up[i], 0);
  const speed = Math.sqrt(Math.max(0, velocity.reduce((s, x) => s + x*x, 0) - vertical*vertical));
  // Use the simulation clock so a paused frame and a scrubbed replay agree.
  const swing = Math.sin(time * 14) * Math.min(.72, speed / 11);
  const lift = Math.tanh(vertical / 5);
  const step = state.grounded ? swing : .26 + .36 * lift;
  const lean = state.diving ? 1.1 : state.wall_sliding ? -.2 : state.grounded ? Math.min(.2, speed * .017) : .08 - lift * .12;
  const spread = state.grounded ? .05 : state.diving ? .18 : .82 - .44 * lift;
  return {left: step, right: -step, lean, spread, bob: state.grounded ? Math.abs(swing) * .042 : 0};
}
export function avatarStatus(state) {
  const a = state.avatar || {}, parts = [];
  if (a.power && a.power !== 'none') parts.push(`${a.power}${a.seconds_left > 0 ? ` ${a.seconds_left.toFixed(1)}s` : ''}`);
  for (const [key, name] of [['wing_seconds','wing'],['metal_seconds','metal'],['vanish_seconds','vanish']]) {
    if (a[key]) parts.push(`${name} ${a[key] < 0 ? '∞' : `${a[key].toFixed(1)}s`}`);
  }
  return parts.join(' · ');
}
export function collectibleVisible(id, state) {
  return !(state?.collected || []).includes(id) && !(state?.expired_collectibles || []).includes(id)
    && (!state?.spawned_collectibles || state.spawned_collectibles.includes(id));
}

export function runtimeEffects(level, state) {
  if (!state) return [];
  const effects = [];
  for (const [id, ai] of Object.entries(state.enemy_ai || {})) {
    if (ai.projectile) effects.push({id: `enemy:${id}`, kind: 'prominence', position: ai.projectile, radius: .24});
  }
  if (state.spraying && state.spray_origin && state.spray_end) effects.push({ id: 'water:spray', kind: 'water', start: state.spray_origin, end: state.spray_end, radius: .05 });
  if (state.riding_yoshi && state.position) effects.push({ id: 'yoshi:mount', kind: 'yoshi', position: state.position.map((x, i) => x - (state.up || [0, 1, 0])[i] * .35), radius: .45 });
  for (const [id, position] of Object.entries(state.clone_positions || {})) {
    const clone = (level.clones || []).find(c => c.id === id);
    effects.push({ id: `clone:${id}`, kind: 'clone', position, radius: clone?.radius || .5 });
  }
  for (const [i, cloud] of (state.cloud_platforms || []).entries()) effects.push({ id: `cloud:${i}`, kind: 'cloud', ...cloud });
  for (const [i, shot] of (state.avatar?.projectiles || []).entries()) effects.push({ id: `projectile:${i}`, kind: 'jet', position: shot.position, start: shot.position, end: shot.position.map((x, j) => x + shot.velocity[j] * .015), radius: .14 });
  for (const [id, lava] of Object.entries(state.lava_prominences || {})) {
    if (lava.visible) effects.push({ id: `prominence:${id}`, kind: 'prominence', position: lava.position, radius: lava.radius });
  }
  for (const [id, segments] of Object.entries(state.hazard_segments || {})) {
    for (const [i, segment] of segments.entries()) effects.push({ id: `hazard:${id}:${i}`, kind: 'jet', ...segment });
  }
  return effects;
}

export class RouteRecording {
  constructor(level, variant, state) {
    this.frames = [{ type: 'start', level: level.id, variant, state: structuredClone(state) }];
  }
  append(action, state) { this.frames.push({ type: 'step', action: [...action], state: structuredClone(state) }); }
  jsonl() { return this.frames.map(frame => JSON.stringify(frame)).join('\n') + '\n'; }
}
