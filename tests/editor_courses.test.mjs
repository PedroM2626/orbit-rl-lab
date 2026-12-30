import test from 'node:test';
import assert from 'node:assert/strict';
import { createPoller, planView, reportLines, routeText, sectionOf, shortReport } from '../editor/courses.mjs';
import { parseRoute } from '../editor/route.mjs';

const completed = { status: 'completed', difficulty: .31, expected_failures: 2.2, route_seconds: 5.5, jumps: [{}, {}],
  hardest_section: { pass_rate: .62 }, tightest_jump: { window_ms: 100 } };

test('a search without a route is not called impossible, and every kind of report has text', () => {
  assert.match(shortReport({ status: 'not_found', covered: .4 }), /No route found.*40%/);
  assert.match(JSON.stringify(reportLines({ status: 'not_found', covered: .4 })), /Not proof/);
  assert.match(shortReport(completed), /Medium · at most 0\.31/);
  assert.deepEqual(reportLines(completed).at(-1), ['Tightest jump', '100 ms window']);
  assert.deepEqual(reportLines({ ...completed, jumps: [], tightest_jump: null }).at(-1), ['Tightest jump', 'No jumps']);
  assert.match(shortReport({ status: 'not_measured', reason: 'coins' }), /coins/);
});

test('the plan keeps proportions inside its box', () => {
  const view = planView({ boxes: [[0, 0, 5, 2, 0, false], [40, 0, 5, 2, 3, true]], spawn: [0, 1, 0], star: [40, 4, 0] });
  for (const r of view.rects) {
    assert.ok(r.x >= 0 && r.x + r.width <= 200 && r.y >= 0 && r.y + r.height <= 90);
    assert.ok(Math.abs(r.width / r.height - 2.5) < 1e-9);
  }
  assert.ok(view.star[0] > view.spawn[0]);
  assert.deepEqual(planView({ boxes: [], spawn: null, star: null }).rects, []);
});

test('polling ends with the job, and when another job replaces it', async () => {
  const answers = [{ id: 1, running: true }, { id: 1, running: true }, { id: 1, running: false }], seen = [];
  const poller = createPoller(async () => answers.shift(), '/x', { wait: async () => {} });
  assert.equal((await poller.start({}, s => seen.push(s.running))).running, false);
  assert.deepEqual(seen, [true, true, false]);
  const replaced = [{ id: 3, running: true }, { id: 4, running: true }];
  assert.equal(await createPoller(async () => replaced.shift(), '/x', { wait: async () => {} }).start({}, () => {}), null);
});

test('a found route opens in the route viewer', () => {
  const state = { position: [0, 0, 0] };
  const route = parseRoute(routeText([{ type: 'start', level: 'a', variant: 'main', state }, { type: 'step', action: [1, 0, 0, 0, 0], state }]));
  assert.equal(route.frames.length, 2);
  assert.ok(route.hasStart);
});

test('an object leads to its section', () => {
  const level = { metadata: { sections: [{ ids: ['a'] }, { ids: ['b', 'c'] }] } };
  assert.deepEqual([{ id: 'c' }, { id: 'goal' }, null].map(object => sectionOf(level, object)), [1, -1, -1]);
  assert.equal(sectionOf({}, { id: 'a' }), -1);
});
