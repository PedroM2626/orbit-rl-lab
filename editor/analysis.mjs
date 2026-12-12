// Route and training analysis, independent of WebGL and the editor session.
import { BASE_RATE } from './playback.mjs';

export function analyzeRoute(frames) {
  const count = new Map(), cells = [], events = [], speed = new Float32Array(frames.length);
  let peak = 1;
  for (let i = 0; i < frames.length; i++) {
    const state = frames[i].state, prev = frames[i - 1]?.state;
    const cell = state.position.map(v => Math.floor(v)).join(',');
    cells.push(cell);
    const visits = (count.get(cell) || 0) + 1;
    count.set(cell, visits);
    peak = Math.max(peak, visits);
    const died = (state.deaths || 0) > (prev?.deaths || 0);
    if (state.success && !prev?.success) events.push({ index: i, name: 'Goal' });
    else if (died || (state.terminated && !state.success)) events.push({ index: i, name: died ? 'Death' : 'End' });
    else if (state.truncated) events.push({ index: i, name: 'Limit' });
    else if (state.health < prev?.health) events.push({ index: i, name: 'Damage' });
    else if (['coins', 'purple_coins', 'red_coins', 'stars'].some(key => state[key] > prev?.[key]))
      events.push({ index: i, name: 'Pickup' });
    if (Array.isArray(state.velocity) && state.velocity.length === 3 && state.velocity.every(Number.isFinite))
      speed[i] = Math.hypot(...state.velocity);
    else if (prev && !died)
      speed[i] = BASE_RATE * Math.hypot(...state.position.map((v, j) => v - prev.position[j]));
  }
  const dwell = Float32Array.from(cells, cell => count.get(cell) / BASE_RATE);
  return { events, speed, dwell, peakSeconds: peak / BASE_RATE };
}

export function trainingRows(text) {
  const source = text.trim();
  let rows;
  try {
    const doc = JSON.parse(source);
    rows = Array.isArray(doc) ? doc : (doc?.history ?? [doc]);
  } catch {
    rows = source.split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line));
  }
  if (!Array.isArray(rows)) throw Error('Expected a training history.');
  const samples = rows.filter(row => Number.isFinite(row?.update) && !row.eval &&
    (Number.isFinite(row.sps) || Number.isFinite(row.reached)));
  if (!samples.length) throw Error('Choose a Sunshine log.jsonl or procedural history.json.');
  return samples;
}

export function chartPoints(values) {
  if (!values.length || !values.every(Number.isFinite)) return '';
  let lo = Infinity, hi = -Infinity;
  for (const value of values) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
  const points = [], stride = Math.max(1, Math.ceil(values.length / 180));
  for (let i = 0; i < values.length; i++) {
    if (i % stride && i !== values.length - 1) continue;
    const y = hi === lo ? 15 : 27 - 24 * (values[i] - lo) / (hi - lo);
    points.push((200 * i / Math.max(1, values.length - 1)).toFixed(2) + ',' + y.toFixed(2));
  }
  return points.join(' ');
}
