import test from 'node:test';
import assert from 'node:assert/strict';
import { Playback, batches, speedLabel, MAX_STEPS_PER_FRAME } from '../editor/playback.mjs';
import { Reloader } from '../editor/reloader.mjs';

test('state machine: play, pause, resume, stop', () => {
  const p = new Playback();
  assert.equal(p.state, 'stopped');
  assert.equal(p.stepsDue(0), 0);
  p.play(); assert.ok(p.playing);
  p.pause(); assert.ok(p.paused);
  p.resume(); assert.ok(p.playing);
  p.togglePause(); assert.ok(p.paused);
  p.stop(); assert.equal(p.state, 'stopped');
  p.pause(); assert.equal(p.state, 'stopped');
});

test('1x runs 30 steps per real second and 4x runs 120', () => {
  const p = new Playback(); p.play();
  p.stepsDue(0);
  let total = 0;
  for (let t = 100; t <= 1000; t += 100) total += p.stepsDue(t);
  assert.equal(total, 30);
  p.setSpeed(4); p.last = 1000;
  total = 0;
  for (let t = 1033; t <= 2000; t += 33) total += p.stepsDue(t);
  assert.ok(total >= 115 && total <= 125, `got ${total}`);
});

test('a stalled frame cannot burst and paused steps are explicit', () => {
  const p = new Playback(); p.play(); p.stepsDue(0);
  assert.ok(p.stepsDue(60000) <= 8);
  p.pause();
  assert.equal(p.stepsDue(100), 0);
  p.stepOnce(3);
  assert.equal(p.stepsDue(110), 3);
  assert.equal(p.stepsDue(120), 0);
  p.resume(); p.stepOnce(5); assert.equal(p.queued, 0);
});

test('max speed saturates the per-frame cap; unknown speeds are rejected', () => {
  const p = new Playback(); p.play(); p.setSpeed('max');
  assert.equal(p.stepsDue(0), MAX_STEPS_PER_FRAME);
  assert.equal(p.stepsDue(16), MAX_STEPS_PER_FRAME);
  assert.throws(() => p.setSpeed(3), /Unsupported/);
  assert.equal(speedLabel('max'), 'Max'); assert.equal(speedLabel(0.5), '0.5×');
});

test('batches split into server-sized requests', () => {
  assert.deepEqual(batches(0), []);
  assert.deepEqual(batches(64), [64]);
  assert.deepEqual(batches(150), [64, 64, 22]);
  assert.deepEqual(batches(5, 2), [2, 2, 1]);
});

function fakeTimers() {
  let now = 0, next = 1; const timers = new Map();
  return {
    setTimer: (fn, ms) => { const id = next++; timers.set(id, { fn, at: now + ms }); return id; },
    clearTimer: id => timers.delete(id),
    advance(ms) { now += ms; for (const [id, t] of [...timers]) if (t.at <= now) { timers.delete(id); t.fn(); } },
    count: () => timers.size
  };
}

test('reloader coalesces bursts into one run', async () => {
  const clock = fakeTimers(); let runs = 0;
  const r = new Reloader(async () => { runs++; }, { delay: 100, ...clock });
  r.request(); clock.advance(50); r.request(); clock.advance(50); r.request();
  assert.equal(runs, 0); assert.ok(r.pending);
  clock.advance(100); await Promise.resolve();
  assert.equal(runs, 1);
});

test('reloader waits for a gizmo drag and a running reload', async () => {
  const clock = fakeTimers(); let runs = 0, release;
  const r = new Reloader(() => { runs++; return new Promise(res => { release = res; }); }, { delay: 10, ...clock });
  r.hold(); r.request(); clock.advance(20); await Promise.resolve();
  assert.equal(runs, 0);
  r.release(); clock.advance(20); await Promise.resolve();
  assert.equal(runs, 1);
  r.request(); clock.advance(20); await Promise.resolve();
  assert.equal(runs, 1);                                   // still running: deferred
  release(); await new Promise(res => setImmediate(res)); clock.advance(20); await Promise.resolve();
  assert.equal(runs, 2);
});

test('flush applies immediately even when auto reload is off', async () => {
  const clock = fakeTimers(); let runs = 0;
  const r = new Reloader(async () => { runs++; }, { ...clock }); r.enabled = false;
  r.request(); clock.advance(1000); await Promise.resolve();
  assert.equal(runs, 0);
  await r.flush(); assert.equal(runs, 1); assert.equal(r.pending, false);
});

test('reloader works with the real timer functions', async () => {
  let runs = 0; const r = new Reloader(async () => { runs++; }, { delay: 5 });
  r.request(); await new Promise(res => setTimeout(res, 40));
  assert.equal(runs, 1);
});
