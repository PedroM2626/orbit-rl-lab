import test from 'node:test';
import assert from 'node:assert/strict';
import { parseRoute, compatibility, summarize, actionsUpTo, stepsFor, divergence, RoutePlayer } from '../editor/route.mjs';
import { RouteRecording } from '../editor/runtime.mjs';

const state = (x, extra = {}) => ({ position: [x, 1, 0], up: [0, 1, 0], stars: 0, coins: 0, ...extra });
const editorRoute = () => {
  const rec = new RouteRecording({ id: 'tutorial' }, 'main', state(0));
  for (let i = 1; i <= 6; i++) rec.append([1, 0, 0, 0, 0], state(i));
  rec.frames.push({ type: 'end', state: state(6) });
  return rec.jsonl();
};

test('editor routes parse, round-trip through RouteRecording and summarize', () => {
  const route = parseRoute(editorRoute(), 'a.jsonl');
  assert.equal(route.hasStart, true);
  assert.equal(route.level, 'tutorial'); assert.equal(route.variant, 'main');
  assert.equal(route.frames.length, 7);
  assert.equal(route.frames[0].action, null);
  const summary = summarize(route);
  assert.equal(summary.steps, 6); assert.ok(Math.abs(summary.seconds - 0.2) < 1e-9); assert.ok(Math.abs(summary.distance - 6) < 1e-9);
});

test('evaluation logs without a start record are accepted with a warning', () => {
  const text = [1, 2, 3].map(i => JSON.stringify({ action: [0, 0, 0, 0, 0], reward: 0.5, state: state(i, { variant: 'main' }) })).join('\n');
  const route = parseRoute('﻿' + text + '\r\n\r\n');
  assert.equal(route.hasStart, false); assert.equal(route.variant, 'main');
  assert.equal(route.warnings.length, 1);
  assert.equal(summarize(route).steps, 3); assert.equal(summarize(route).reward, 1.5);
});

test('actions and step counts to reach a frame follow each layout', () => {
  const withStart = parseRoute(editorRoute());
  assert.equal(actionsUpTo(withStart, 0).length, 0); assert.equal(stepsFor(withStart, 0), 0);
  assert.equal(actionsUpTo(withStart, 4).length, 4); assert.equal(stepsFor(withStart, 4), 4);
  assert.equal(actionsUpTo(withStart, 99).length, 6);
  const log = parseRoute([1, 2, 3].map(i => JSON.stringify({ action: [i / 10, 0, 0, 0, 0], state: state(i) })).join('\n'));
  assert.equal(actionsUpTo(log, 0).length, 1); assert.equal(stepsFor(log, 0), 1);
  assert.deepEqual(actionsUpTo(log, 2).map(a => a[0]), [0.1, 0.2, 0.3]);
});

test('malformed files are rejected with the offending line', () => {
  assert.throws(() => parseRoute('{"type":"start"', 'x'), /line 1 is not valid JSON/);
  assert.throws(() => parseRoute(''), /no frames/);
  assert.throws(() => parseRoute('{"type":"step","action":[0,0,0,0,0],"state":{"position":[1,2]}}'), /3-number position/);
  assert.throws(() => parseRoute('{"type":"step","action":[0,0],"state":{"position":[1,2,3]}}'), /action with 5 or 8/);
  assert.throws(() => parseRoute('{"type":"jump","state":{"position":[1,2,3]}}'), /unknown type/);
  assert.throws(() => parseRoute('[1]'), /not an object/);
  const mixed = [JSON.stringify({ action: [0, 0, 0, 0, 0], state: state(1) }), JSON.stringify({ action: [0, 0, 0, 0, 0, 0, 0, 0], state: state(2) })].join('\n');
  assert.throws(() => parseRoute(mixed), /changes the action length/);
  const two = editorRoute() + editorRoute();
  assert.throws(() => parseRoute(two), /second route/);
  assert.throws(() => parseRoute('{"type":"step","action":[0,0,0,0,"x"],"state":{"position":[1,2,3]}}'), /action with 5 or 8/);
});

test('compatibility names a different level or variant', () => {
  const route = parseRoute(editorRoute());
  assert.deepEqual(compatibility(route, { id: 'tutorial' }, 'main'), []);
  assert.equal(compatibility(route, { id: 'other' }, 'main').length, 1);
  assert.equal(compatibility(route, { id: 'tutorial' }, 'other').length, 1);
  // The empty variant is the level's default variant.
  assert.deepEqual(compatibility(route, { id: 'tutorial', default_variant: 'main' }, ''), []);
  assert.deepEqual(compatibility(parseRoute(editorRoute().replace('"main"', '""')), { id: 'tutorial', default_variant: 'main' }, 'main'), []);
});

test('divergence is the distance between positions', () => {
  assert.equal(divergence({ position: [0, 0, 0] }, { position: [3, 4, 0] }), 5);
  assert.equal(divergence({}, { position: [0, 0, 0] }), null);
});

test('the player scrubs, plays at the chosen speed, stops or loops at the end', () => {
  const route = parseRoute(editorRoute());
  const player = new RoutePlayer(route);
  assert.equal(player.seek(99), 6); assert.equal(player.seek(-3), 0); assert.equal(player.seek('2'), 2);
  player.seek(0); player.play();
  player.advance(0);
  assert.equal(player.advance(100), true);          // 100 ms at 30 Hz = 3 frames
  assert.equal(player.index, 3);
  player.setSpeed(2); player.advance(200);          // 100 ms at 2x = 6 frames, clamped to the end
  assert.equal(player.index, 6); assert.equal(player.playing, false);
  player.play(); assert.equal(player.index, 0); assert.equal(player.playing, true);   // restart from the beginning
  player.loop = true; player.setSpeed(1); player.advance(1000); player.advance(1100); player.advance(1200);
  assert.ok(player.playing && player.index >= 0 && player.index <= 6);
  player.step(1); assert.equal(player.playing, false);
  assert.throws(() => player.setSpeed(0), /Unsupported/);
  const paused = new RoutePlayer(route); assert.equal(paused.advance(0), false); assert.equal(paused.advance(500), false);
});
