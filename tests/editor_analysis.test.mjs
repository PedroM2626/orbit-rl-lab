import test from 'node:test';
import assert from 'node:assert/strict';
import { analyzeRoute, chartPoints, trainingRows } from '../editor/analysis.mjs';
import { avatarPose } from '../editor/runtime.mjs';

test('route dwell counts revisits in a 3D cell and preserves event indices', () => {
  const frames = [
    {position:[0,0,0], health:8, coins:0}, {position:[.1,0,0], health:7, coins:0},
    {position:[0,1,0], coins:1}, {position:[0,0,0], deaths:1},
    {position:[0,0,2], deaths:1, success:true}
  ].map(state => ({state}));
  const result = analyzeRoute(frames);
  assert.deepEqual(result.events.map(e => [e.index,e.name]), [[1,'Damage'],[2,'Pickup'],[3,'Death'],[4,'Goal']]);
  assert.equal(result.peakSeconds, .1);
  assert.equal(result.speed[1], 3);
  assert.equal(result.speed[3], 0);
  assert.ok(result.dwell[0] > result.dwell[2]);
});

test('training graphs accept both record formats, skip evaluation rows and bound chart size', () => {
  const log = '{"update":1,"sps":36}\n{"update":1,"eval":"final","sps":36}';
  assert.deepEqual(trainingRows(log), [{update:1,sps:36}]);
  assert.equal(trainingRows('{"history":[{"update":1,"reached":0.8}]}')[0].reached, .8);
  assert.throws(() => trainingRows('{"state":{}}'));
  assert.equal(chartPoints([4,4]), '0.00,15.00 200.00,15.00');
  assert.ok(chartPoints(Array(5000).fill(0)).split(' ').length <= 181);
});

test('airborne pose changes with motion along local gravity and freezes while paused', () => {
  const state = {time:4, up:[1,0,0], velocity:[8,0,0], grounded:false};
  const a = avatarPose(state), b = avatarPose({...state, velocity:[-8,0,0]});
  assert.ok(b.spread > a.spread);
  assert.deepEqual(avatarPose(state), a);
  assert.deepEqual(a, avatarPose({...state, up:[0,1,0], velocity:[0,8,0]}));
});
