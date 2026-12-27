import test from 'node:test';
import assert from 'node:assert/strict';
import { groupStages, moved } from '../editor/join.mjs';

test('stages are grouped by game, originals first, without courses that cannot be joined', () => {
  const level = (file, game, name, joinable = true) => ({ file, game, name, joinable });
  const groups = groupStages([level('active/b.json', 'mario64', 'A'), level('b.json', 'mario64', 'B'), level('g.json', 'galaxy', 'G'), level('joined/x.json', 'galaxy', 'X', false)]);
  assert.deepEqual(groups.map(g => [g.label, g.levels.map(l => l.file)]), [['Mario 64', ['b.json', 'active/b.json']], ['Galaxy', ['g.json']]]);
});

test('a stage moves one place and stays inside the list', () => {
  assert.deepEqual(moved(['a', 'b', 'c'], 1, 1), ['a', 'c', 'b']);
  assert.deepEqual(moved(['a', 'b'], 0, -1), ['a', 'b']);
  assert.deepEqual(moved(['a', 'b'], 1, 1), ['a', 'b']);
});
