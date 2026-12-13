import test from 'node:test';
import assert from 'node:assert/strict';
import { collectibleVisible, runtimeEffects, RouteRecording, facingHeading, avatarPose, characterChoices } from '../editor/runtime.mjs';

test('facing uses native local gravity and animation never mutates state', () => {
  assert.equal(facingHeading({up:[0,1,0],facing:[0,0,1]}),0);
  assert.equal(facingHeading({up:[0,1,0],facing:[1,0,0]}),90);
  assert.equal(facingHeading({up:[1,0,0],facing:[0,1,0]}),0);
  const state = {up:[0,1,0],velocity:[5,0,0],grounded:true,time:.2};
  const before = structuredClone(state);
  assert.notEqual(avatarPose(state).left, 0);
  assert.deepEqual(avatarPose(state,false),{left:0,right:0,lean:0,bob:0});
  assert.deepEqual(state,before);
  assert.deepEqual(characterChoices('mario64_ds'),['mario','luigi','wario','yoshi']);
  assert.deepEqual(characterChoices('galaxy'),['mario','luigi']);
});

test('prominence drawing follows visibility independently of its active hidden sensor', () => {
  const state={lava_prominences:{hidden:{visible:false,position:[1,2,3],radius:1.2},moving:{visible:true,position:[4,5,6],radius:1.2}}};
  const before=structuredClone(state);
  const effects=runtimeEffects({},state).filter(e=>e.kind==='prominence');
  assert.deepEqual(effects,[{id:'prominence:moving',kind:'prominence',position:[4,5,6],radius:1.2}]);
  assert.deepEqual(state,before);
});

test('runtime reveals spawned rewards and removes collected or expired rewards', () => {
  assert.equal(collectibleVisible('star', null), true);
  assert.equal(collectibleVisible('star', { spawned_collectibles: [] }), false);
  assert.equal(collectibleVisible('star', { spawned_collectibles: ['star'] }), true);
  assert.equal(collectibleVisible('star', { spawned_collectibles: ['star'], expired_collectibles: ['star'] }), false);
  assert.equal(collectibleVisible('star', { collected: ['star'] }), false);
});

test('effects disappear when the simulation stops or hazards expire', () => {
  const level = { clones: [{ id: 'chaser', radius: .7 }] };
  const state = { clone_positions: { chaser: [1, 2, 3] }, cloud_platforms: [{ position: [3, 4, 5], size: [3, .25, 2] }], hazard_segments: { flame: [{ start: [0, 0, 0], end: [0, 0, 2], radius: .5 }] } };
  const effects = runtimeEffects(level, state);
  assert.equal(effects.length, 3);
  assert.equal(effects.find(e => e.kind === 'clone').radius, .7);
  assert.equal(runtimeEffects(level, {}).length, 0);
  assert.equal(runtimeEffects(level, null).length, 0);
});

test('recorded controls and positions are immutable and exported in order', () => {
  const state = { position: [1, 2, 3], steps: 0 };
  const route = new RouteRecording({ id: 'course' }, 'main', state);
  const action = [1, 0, 1, 0, 0];
  state.steps = 1; route.append(action, state);
  state.position[0] = 99; action[0] = -1;
  const frames = route.jsonl().trim().split('\n').map(JSON.parse);
  assert.equal(frames[0].state.steps, 0);
  assert.equal(frames[1].state.steps, 1);
  assert.equal(frames[1].state.position[0], 1);
  assert.equal(frames[1].action[0], 1);
});

test('spray and mounted Yoshi use runtime endpoints and local gravity', () => {
  const state = { spraying: true, spray_origin: [1, 2, 3], spray_end: [1, 2, 6], riding_yoshi: true, position: [3, 4, 5], up: [1, 0, 0] };
  const effects = runtimeEffects({}, state);
  assert.deepEqual(effects.find(e => e.kind === 'water').end, [1, 2, 6]);
  assert.deepEqual(effects.find(e => e.kind === 'yoshi').position, [2.65, 4, 5]);
  assert.deepEqual(runtimeEffects({}, { ...state, spraying: false, riding_yoshi: false }), []);
});

test('Sunshine recordings retain all eight controls', () => {
  const recording = new RouteRecording({ id: 'sms' }, 'main', { position: [0, 0, 0] });
  const action = [0, 1, 0, 0, 1, 0, 1, -.5];
  recording.append(action, { position: [0, 0, 1] });
  assert.deepEqual(JSON.parse(recording.jsonl().trim().split('\n')[1]).action, action);
});

test('a live actor shot follows native state and disappears on impact', () => {
  const state = { enemy_ai: { guard: { projectile: [1, 2, 3] } } };
  assert.deepEqual(runtimeEffects({}, state), [{id:'enemy:guard',kind:'prominence',position:[1,2,3],radius:.24}]);
  state.enemy_ai.guard.projectile = null;
  assert.deepEqual(runtimeEffects({}, state), []);
});
