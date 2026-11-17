// Runtime presentation and recording helpers shared by the editor and its tests.
export function collectibleVisible(id, state) {
  return !(state?.collected || []).includes(id) && !(state?.expired_collectibles || []).includes(id)
    && (!state?.spawned_collectibles || state.spawned_collectibles.includes(id));
}

export function runtimeEffects(level, state) {
  if (!state) return [];
  const effects = [];
  for (const [id, position] of Object.entries(state.clone_positions || {})) {
    const clone = (level.clones || []).find(c => c.id === id);
    effects.push({ id: `clone:${id}`, kind: 'clone', position, radius: clone?.radius || .5 });
  }
  for (const [i, cloud] of (state.cloud_platforms || []).entries()) effects.push({ id: `cloud:${i}`, kind: 'cloud', ...cloud });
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
