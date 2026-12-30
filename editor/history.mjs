// Undo/redo for level documents. Operations are structural (an object replaced,
// inserted or removed; a top-level key changed) so a huge imported mesh array is
// never cloned just because a platform moved. Pure data: no DOM, no Three.js.
const clone = value => value === undefined ? undefined : structuredClone(value);

export class History {
  constructor(limit = 300, mergeWindowMs = 450) {
    this.limit = limit;
    this.mergeWindowMs = mergeWindowMs;
    this.undoStack = [];
    this.redoStack = [];
  }
  get canUndo() { return this.undoStack.length > 0; }
  get canRedo() { return this.redoStack.length > 0; }
  clear() { this.undoStack.length = 0; this.redoStack.length = 0; }
  // `now` is injectable so tests do not depend on wall-clock time.
  record(op, now = Date.now()) {
    const last = this.undoStack.at(-1);
    // Consecutive edits to the same object (a drag, typing in a field) form one step.
    if (last && op.type === 'set' && last.type === 'set' && last.group === op.group && last.index === op.index && now - last.time <= this.mergeWindowMs) {
      last.after = op.after; last.time = now; this.redoStack.length = 0;
      return last;
    }
    if (last && op.type === 'root' && last.type === 'root' && last.key === op.key && now - last.time <= this.mergeWindowMs) {
      last.after = op.after; last.time = now; this.redoStack.length = 0;
      return last;
    }
    const entry = { ...op, time: now };
    this.undoStack.push(entry);
    if (this.undoStack.length > this.limit) this.undoStack.shift();
    this.redoStack.length = 0;
    return entry;
  }
  // Applies the inverse of the newest operation to `level`; returns it (or null).
  undo(level) {
    const op = this.undoStack.pop();
    if (!op) return null;
    apply(level, op, true);
    this.redoStack.push(op);
    return op;
  }
  redo(level) {
    const op = this.redoStack.pop();
    if (!op) return null;
    apply(level, op, false);
    this.undoStack.push(op);
    return op;
  }
  describe() {
    const op = this.undoStack.at(-1);
    return op ? label(op) : '';
  }
}

export function label(op) {
  if (op.type === 'set') return `Edit ${op.group}[${op.index}]`;
  if (op.type === 'insert') return `Add ${op.group}`;
  if (op.type === 'remove') return `Delete ${op.group}`;
  if (op.type === 'root') return `Edit ${op.key}`;
  if (op.type === 'level') return op.name;
  return op.type;
}

function apply(level, op, reverse) {
  if (op.type === 'set') {
    level[op.group][op.index] = clone(reverse ? op.before : op.after);
  } else if (op.type === 'insert' || op.type === 'remove') {
    const inserting = (op.type === 'insert') !== reverse;
    if (inserting) { level[op.group] ||= []; level[op.group].splice(op.index, 0, clone(op.object)); }
    else level[op.group].splice(op.index, 1);
  } else if (op.type === 'root') {
    const value = reverse ? op.before : op.after;
    if (value === undefined) delete level[op.key]; else level[op.key] = clone(value);
  } else if (op.type === 'level') {
    for (const [key, value] of Object.entries(reverse ? op.before : op.after)) if (value === undefined) delete level[key]; else level[key] = clone(value);
  } else throw new Error(`Unknown history operation ${op.type}`);
}

// Replaces the content of `level` by that of `next` as one undo step. Only the keys that differ are kept.
export function replaceLevel(history, level, next, name) {
  const before = {}, after = {};
  for (const key of new Set([...Object.keys(level), ...Object.keys(next)])) {
    if (JSON.stringify(level[key]) === JSON.stringify(next[key])) continue;
    before[key] = clone(level[key]); after[key] = clone(next[key]);
  }
  if (!Object.keys(after).length) return false;
  const op = { type: 'level', name, before, after };
  apply(level, op, false);
  history.record(op);
  return true;
}

// Selection to restore after applying an operation: the object that changed.
export function selectionAfter(op, reverse) {
  if (op.type === 'set') return { group: op.group, index: op.index };
  if (op.type === 'insert') return reverse ? null : { group: op.group, index: op.index };
  if (op.type === 'remove') return reverse ? { group: op.group, index: op.index } : null;
  return null;
}

// Top-level keys that hold object arrays tracked per object; all others are "root" data.
export const OBJECT_GROUPS = ['platforms', 'meshes', 'collectibles', 'enemies', 'hazards', 'gravity_fields', 'waypoints', 'switches', 'breakables', 'poles', 'hearts', 'refills', 'launchers', 'gravity_roads'];

// Tracks the last committed JSON of the selected object and the root keys, so any
// in-place edit can be turned into one operation without touching each edit site.
export class ChangeTracker {
  constructor(history) { this.history = history; this.objectJson = null; this.rootJson = new Map(); }
  syncObject(object) { this.objectJson = object === undefined || object === null ? null : JSON.stringify(object); }
  syncRoot(level) {
    this.rootJson.clear();
    for (const key of Object.keys(level || {})) if (!OBJECT_GROUPS.includes(key)) this.rootJson.set(key, JSON.stringify(level[key]));
  }
  // Records the difference between the committed copy and the live object. Returns true if recorded.
  commitObject(group, index, object, now) {
    if (this.objectJson === null || object === undefined) { this.syncObject(object); return false; }
    const after = JSON.stringify(object);
    if (after === this.objectJson) return false;
    this.history.record({ type: 'set', group, index, before: JSON.parse(this.objectJson), after: JSON.parse(after) }, now);
    this.objectJson = after;
    return true;
  }
  commitRoot(level, now) {
    let changed = false;
    const keys = new Set([...this.rootJson.keys(), ...Object.keys(level).filter(key => !OBJECT_GROUPS.includes(key))]);
    for (const key of keys) {
      const before = this.rootJson.get(key);
      const after = level[key] === undefined ? undefined : JSON.stringify(level[key]);
      if (before === after) continue;
      this.history.record({ type: 'root', key, before: before === undefined ? undefined : JSON.parse(before), after: after === undefined ? undefined : JSON.parse(after) }, now);
      if (after === undefined) this.rootJson.delete(key); else this.rootJson.set(key, after);
      changed = true;
    }
    return changed;
  }
}
