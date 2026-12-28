import test from 'node:test';
import assert from 'node:assert/strict';
import { STYLES, STYLE_ORDER, VIEW_MODES, VIEW_ORDER, CAMERA_MODES, CAMERA_ORDER, OVERLAYS, ENV_THEMES, ENV_THEME_ORDER, resolveStyle, resolveView, resolveCamera, resolveTheme, materialKind, slopeClass, renderPlan, COLLISION_COLORS } from '../editor/looks.mjs';

test('every ordered id has a definition and a label', () => {
  for (const id of STYLE_ORDER) assert.equal(STYLES[id].id, id);
  for (const id of VIEW_ORDER) assert.ok(VIEW_MODES[id].label, id);
  for (const id of CAMERA_ORDER) assert.ok(CAMERA_MODES[id].label, id);
  for (const o of Object.values(OVERLAYS)) assert.ok(o.label);
  assert.equal(resolveStyle('nope').id, 'standard');
  assert.equal(resolveView('nope'), VIEW_MODES.shaded);
  assert.equal(resolveCamera('nope'), CAMERA_MODES.free);
});

test('styles are ordered by rendering cost, headless draws nothing', () => {
  const costs = STYLE_ORDER.map(id => STYLES[id].cost);
  assert.deepEqual(costs, [...costs].sort((a, b) => a - b));
  assert.equal(STYLES.headless.draw, false);
  assert.equal(STYLES.headless.defaultSpeed, 'max');
  const t = STYLES.training;
  for (const key of ['edges', 'shadows', 'textures', 'effects', 'particles', 'glow']) assert.equal(t[key], false, key);
  assert.equal(STYLES.detailed.shadows && STYLES.detailed.textures && STYLES.detailed.particles, true);
});

test('render plan scales resolution and only uses the pack when installed', () => {
  assert.equal(renderPlan('headless').frameIntervalMs, 0);
  const training = renderPlan('training', { devicePixelRatio: 2 });
  assert.ok(training.pixelRatio < renderPlan('standard', { devicePixelRatio: 2 }).pixelRatio);
  assert.equal(training.frameIntervalMs, 1000 / 30);
  assert.equal(renderPlan('detailed', { packInstalled: false }).texturesFromPack, false);
  assert.equal(renderPlan('detailed', { packInstalled: true }).texturesFromPack, true);
  assert.equal(renderPlan('standard', { packInstalled: true }).texturesFromPack, false);
  assert.equal(renderPlan('detailed', { quality: 0.5 }).shadowMapSize, 1024);
  assert.equal(renderPlan('training').shadowMapSize, 0);
});

test('material names fall back to default and slopes are classified', () => {
  assert.equal(materialKind({ material: 'ice' }), 'ice');
  assert.equal(materialKind({ material: 'unobtainium' }), 'default');
  assert.equal(materialKind(undefined), 'default');
  assert.deepEqual(['floor', 'slope', 'wall', 'ceiling'], [1, 0.5, 0, -1].map(slopeClass));
  for (const k of ['floor', 'slope', 'wall', 'ceiling']) assert.ok(COLLISION_COLORS[k]);
});

test('environment themes auto-detect lava, space, and day stages', () => {
  for (const id of ENV_THEME_ORDER) assert.equal(ENV_THEMES[id].id, id);
  assert.equal(resolveTheme('space', { id: 'bob', physics_profile: 'mario64' }), 'space');
  assert.equal(resolveTheme('auto', { id: 'center_of_the_universe', hazards: [{ kind: 'lava_prominence' }] }), 'lava');
  assert.equal(resolveTheme('auto', { id: 'sweet_sweet', physics_profile: 'galaxy', hazards: [] }), 'space');
  assert.equal(resolveTheme('auto', { id: 'bob_omb', physics_profile: 'mario64', hazards: [] }), 'day');
  assert.ok(OVERLAYS.signals && OVERLAYS.hazardPaths);
});
