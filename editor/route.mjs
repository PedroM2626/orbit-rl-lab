// Recorded routes: parsing, validation and scrubbing. Pure data, no DOM or Three.js.
//
// Two JSONL layouts are accepted:
//   * editor routes   {"type":"start","level","variant","state"} then {"type":"step","action","state"}…
//                     optionally closed by {"type":"end","state"};
//   * evaluation logs {"action":[…],"reward":…,"state":{…}} per step, with no start record
//                     (see tools/evaluate*.py); frame 0 is then the first state after step 1.
// A route is a viewing aid: states are shown as recorded. "Run from here" re-simulates the
// recorded actions natively, which is exact only when level, variant and seed match.
import { BASE_RATE } from './playback.mjs';

export const MAX_ROUTE_FRAMES = 400_000;

const isVector = value => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);

export function parseRoute(text, name = 'route') {
  const lines = String(text).replace(/^﻿/, '').split(/\r?\n/);
  const frames = [];
  let level = null, variant = null, hasStart = false, width = null;
  const warnings = [];
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw) continue;
    let record;
    try { record = JSON.parse(raw); } catch (error) { throw new Error(`${name}: line ${i + 1} is not valid JSON (${error.message})`); }
    if (!record || typeof record !== 'object' || Array.isArray(record)) throw new Error(`${name}: line ${i + 1} is not an object`);
    if (record.type === 'end') continue;
    if (record.type !== undefined && record.type !== 'start' && record.type !== 'step') throw new Error(`${name}: line ${i + 1} has unknown type "${record.type}"`);
    if (!record.state || !isVector(record.state.position)) throw new Error(`${name}: line ${i + 1} has no state with a 3-number position`);
    if (record.type === 'start') {
      if (frames.length) throw new Error(`${name}: line ${i + 1} starts a second route in the same file`);
      hasStart = true; level = record.level ?? null; variant = record.variant ?? null;
      frames.push({ state: record.state, action: null, reward: 0 });
      continue;
    }
    const action = record.action;
    if (!Array.isArray(action) || !action.every(Number.isFinite) || ![5, 8].includes(action.length)) throw new Error(`${name}: line ${i + 1} needs an action with 5 or 8 numbers`);
    if (width === null) width = action.length;
    else if (action.length !== width) throw new Error(`${name}: line ${i + 1} changes the action length from ${width} to ${action.length}`);
    frames.push({ state: record.state, action, reward: Number.isFinite(record.reward) ? record.reward : 0 });
    if (frames.length > MAX_ROUTE_FRAMES) throw new Error(`${name}: more than ${MAX_ROUTE_FRAMES} frames`);
  }
  if (!frames.length) throw new Error(`${name}: no frames found`);
  if (!hasStart) {
    variant = frames.find(f => typeof f.state.variant === 'string')?.state.variant ?? null;
    warnings.push('No start record: this looks like an evaluation log, so frame 0 is the state after the first action and Run from here cannot reproduce the very first position.');
  }
  return { name, level, variant, hasStart, frames, actionWidth: width, warnings };
}

// Whether the loaded level can be expected to reproduce the route.
export function compatibility(route, level, variant) {
  const problems = [];
  // The empty variant means the level's default one, so "" and its default_variant are the same run.
  const resolve = value => value || level?.default_variant || '';
  if (route.level && level?.id && route.level !== level.id) problems.push(`recorded on level "${route.level}", but "${level.id}" is loaded`);
  if (route.variant !== null && route.variant !== undefined && resolve(variant) !== resolve(route.variant)) problems.push(`recorded on variant "${route.variant || 'Default'}", but "${variant || 'Default'}" is selected`);
  return problems;
}

export function summarize(route) {
  const { frames } = route;
  let distance = 0;
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1].state.position, b = frames[i].state.position;
    distance += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const last = frames.at(-1).state;
  const steps = frames.length - (route.hasStart ? 1 : 0);
  return {
    frames: frames.length, steps, seconds: steps / BASE_RATE, distance,
    reward: frames.reduce((sum, f) => sum + f.reward, 0),
    stars: last.stars ?? 0, coins: last.coins ?? 0, deaths: last.deaths ?? 0,
    success: !!last.success, terminated: !!last.terminated, truncated: !!last.truncated
  };
}

// Actions that lead from the level's start to frame `index`. With a start record, frame i>0 holds the
// action that produced it; in evaluation logs every frame (including frame 0) holds one.
export function actionsUpTo(route, index) {
  const out = [];
  const end = Math.min(Math.max(0, index | 0), route.frames.length - 1);
  for (let i = route.hasStart ? 1 : 0; i <= end; i++) out.push(route.frames[i].action);
  return out;
}

// Number of native actions that must be applied to reproduce frame `index`.
export function stepsFor(route, index) {
  const end = Math.min(Math.max(0, index | 0), route.frames.length - 1);
  return route.hasStart ? end : end + 1;
}

// Compares the state reached by re-simulation with the recorded one.
export function divergence(recorded, actual) {
  const a = recorded?.position, b = actual?.position;
  if (!isVector(a) || !isVector(b)) return null;
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

// Scrubbing and timed playback over a route. `now` is a millisecond timestamp.
export class RoutePlayer {
  constructor(route) { this.route = route; this.index = 0; this.playing = false; this.speed = 1; this.loop = false; this.accumulator = 0; this.last = null; }
  get length() { return this.route.frames.length; }
  get lastIndex() { return this.route.frames.length - 1; }
  get atEnd() { return this.index >= this.lastIndex; }
  get frame() { return this.route.frames[this.index]; }
  seek(index) { this.index = Math.min(Math.max(0, Math.round(Number(index) || 0)), this.lastIndex); this.accumulator = 0; this.last = null; return this.index; }
  play() { if (this.atEnd) this.seek(0); this.playing = true; this.accumulator = 0; this.last = null; }
  pause() { this.playing = false; this.last = null; }
  toggle() { if (this.playing) this.pause(); else this.play(); return this.playing; }
  step(delta = 1) { this.pause(); return this.seek(this.index + delta); }
  setSpeed(speed) { if (!(speed > 0) || speed > 64) throw new Error(`Unsupported speed ${speed}`); this.speed = speed; this.accumulator = 0; }
  // Advances according to elapsed real time; returns true if the frame changed.
  advance(now) {
    if (!this.playing) return false;
    if (this.last === null) { this.last = now; return false; }
    const elapsed = Math.min(Math.max(0, now - this.last), 250);
    this.last = now;
    this.accumulator += elapsed / 1000 * BASE_RATE * this.speed;
    const whole = Math.floor(this.accumulator);
    if (!whole) return false;
    this.accumulator -= whole;
    const before = this.index;
    let next = this.index + whole;
    if (next > this.lastIndex) {
      if (this.loop) next = next % (this.lastIndex + 1);
      else { next = this.lastIndex; this.playing = false; }
    }
    this.index = next;
    return this.index !== before;
  }
}
