import test from 'node:test';
import assert from 'node:assert/strict';
import { History, ChangeTracker, replaceLevel, selectionAfter } from '../editor/history.mjs';

const level = () => ({ name: 'a', platforms: [{ id: 'p0', position: [0, 0, 0] }, { id: 'p1', position: [1, 0, 0] }], collectibles: [] });

test('set operations undo and redo without sharing references', () => {
  const doc = level(), history = new History();
  const before = structuredClone(doc.platforms[0]);
  doc.platforms[0].position = [5, 0, 0];
  history.record({ type: 'set', group: 'platforms', index: 0, before, after: structuredClone(doc.platforms[0]) }, 0);
  assert.ok(history.canUndo && !history.canRedo);
  history.undo(doc);
  assert.deepEqual(doc.platforms[0].position, [0, 0, 0]);
  history.redo(doc);
  assert.deepEqual(doc.platforms[0].position, [5, 0, 0]);
  history.undo(doc); doc.platforms[0].position[0] = 99;
  history.redo(doc);
  assert.deepEqual(doc.platforms[0].position, [5, 0, 0]);
});

test('a drag within the merge window is one undo step, a pause starts another', () => {
  const doc = level(), history = new History(300, 450);
  const rec = (x, t) => history.record({ type: 'set', group: 'platforms', index: 0, before: { id: 'p0', position: [x - 1, 0, 0] }, after: { id: 'p0', position: [x, 0, 0] } }, t);
  rec(1, 0); rec(2, 100); rec(3, 200);
  assert.equal(history.undoStack.length, 1);
  assert.deepEqual(history.undoStack[0].before.position, [0, 0, 0]);
  assert.deepEqual(history.undoStack[0].after.position, [3, 0, 0]);
  rec(4, 5000);
  assert.equal(history.undoStack.length, 2);
  void doc;
});

test('insert and remove restore the exact index and clear redo on a new edit', () => {
  const doc = level(), history = new History();
  const removed = doc.platforms.splice(0, 1)[0];
  history.record({ type: 'remove', group: 'platforms', index: 0, object: removed }, 0);
  assert.equal(doc.platforms.length, 1);
  history.undo(doc);
  assert.equal(doc.platforms[0].id, 'p0');
  history.redo(doc);
  assert.equal(doc.platforms[0].id, 'p1');
  history.undo(doc);
  history.record({ type: 'insert', group: 'collectibles', index: 0, object: { id: 'c' } }, 9999);
  assert.equal(history.canRedo, false);
  doc.collectibles.push({ id: 'c' });
  history.undo(doc);
  assert.equal(doc.collectibles.length, 0);
});

test('root keys can be created, edited and deleted through history', () => {
  const doc = level(), history = new History();
  history.record({ type: 'root', key: 'gravity', before: undefined, after: 9 }, 0);
  doc.gravity = 9;
  history.undo(doc);
  assert.equal('gravity' in doc, false);
  history.redo(doc);
  assert.equal(doc.gravity, 9);
});

test('the stack is bounded and unknown operations fail loudly', () => {
  const history = new History(3);
  for (let i = 0; i < 10; i++) history.record({ type: 'insert', group: 'platforms', index: i, object: { i } }, i * 10000);
  assert.equal(history.undoStack.length, 3);
  history.undoStack.push({ type: 'bogus' });
  assert.throws(() => history.undo(level()), /Unknown history operation/);
});

test('ChangeTracker turns in-place edits into operations and ignores no-ops', () => {
  const doc = level(), history = new History(), tracker = new ChangeTracker(history);
  tracker.syncObject(doc.platforms[0]); tracker.syncRoot(doc);
  assert.equal(tracker.commitObject('platforms', 0, doc.platforms[0], 0), false);
  doc.platforms[0].position = [2, 2, 2];
  assert.equal(tracker.commitObject('platforms', 0, doc.platforms[0], 10), true);
  doc.name = 'b';
  assert.equal(tracker.commitRoot(doc, 20), true);
  assert.equal(tracker.commitRoot(doc, 30), false);
  assert.equal(history.undoStack.length, 2);
  history.undo(doc); history.undo(doc);
  assert.equal(doc.name, 'a');
  assert.deepEqual(doc.platforms[0].position, [0, 0, 0]);
});

test('selectionAfter points at the object that changed', () => {
  assert.deepEqual(selectionAfter({ type: 'set', group: 'g', index: 2 }, true), { group: 'g', index: 2 });
  assert.equal(selectionAfter({ type: 'insert', group: 'g', index: 2 }, true), null);
  assert.deepEqual(selectionAfter({ type: 'remove', group: 'g', index: 2 }, true), { group: 'g', index: 2 });
});

test('a whole-level change is one undo step and leaves untouched keys alone', () => {
  const doc = level(), kept = doc.collectibles, history = new History();
  const original = structuredClone(doc);
  const next = { ...structuredClone(doc), platforms: [{ id: 'new' }], metadata: { a: 1 } };
  assert.ok(replaceLevel(history, doc, next, 'Regenerate'));
  assert.deepEqual(doc, next);
  assert.equal(doc.collectibles, kept);
  assert.equal(history.describe(), 'Regenerate');
  history.undo(doc);
  assert.deepEqual(doc, original);
  assert.ok(!('metadata' in doc));
  history.redo(doc);
  assert.deepEqual(doc, next);
  assert.equal(replaceLevel(history, doc, structuredClone(doc), 'Same'), false);
});
