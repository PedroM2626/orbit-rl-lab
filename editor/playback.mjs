// Play / Pause / Step / Stop state machine and fixed-rate step scheduling.
// The native simulator advances in fixed 1/30 s actions. This module decides how
// many to run per animation frame for the chosen speed; it never touches the DOM.
export const BASE_RATE = 30;                       // simulator actions per real second at 1x
export const SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 'max'];
export const MAX_STEPS_PER_REQUEST = 64;           // server cap per HTTP call
export const MAX_STEPS_PER_FRAME = 64;

export class Playback {
  constructor() { this.state = 'stopped'; this.speed = 1; this.accumulator = 0; this.queued = 0; this.last = null; }
  get playing() { return this.state === 'playing'; }
  get paused() { return this.state === 'paused'; }
  get active() { return this.state !== 'stopped'; }
  play() { this.state = 'playing'; this.accumulator = 0; this.queued = 0; this.last = null; return this.state; }
  pause() { if (this.state === 'playing') this.state = 'paused'; this.last = null; return this.state; }
  resume() { if (this.state === 'paused') { this.state = 'playing'; this.accumulator = 0; this.last = null; } return this.state; }
  togglePause() { return this.state === 'playing' ? this.pause() : this.resume(); }
  stop() { this.state = 'stopped'; this.accumulator = 0; this.queued = 0; this.last = null; return this.state; }
  // Frame advance: only meaningful while paused (Unity's Step button).
  stepOnce(count = 1) { if (this.state === 'paused') this.queued += Math.max(1, count | 0); return this.queued; }
  setSpeed(speed) {
    if (!SPEEDS.includes(speed)) throw new Error(`Unsupported speed ${speed}`);
    this.speed = speed; this.accumulator = 0; return speed;
  }
  // Number of simulator actions to run now. `now` is a millisecond timestamp.
  stepsDue(now) {
    if (this.state === 'stopped') return 0;
    if (this.state === 'paused') { const n = Math.min(this.queued, MAX_STEPS_PER_FRAME); this.queued -= n; this.last = null; return n; }
    if (this.last === null) { this.last = now; return this.speed === 'max' ? MAX_STEPS_PER_FRAME : 0; }
    const elapsed = Math.min(Math.max(0, now - this.last), 250);   // a background tab must not burst
    this.last = now;
    if (this.speed === 'max') return MAX_STEPS_PER_FRAME;
    this.accumulator += elapsed / 1000 * BASE_RATE * this.speed;
    const whole = Math.min(Math.floor(this.accumulator), MAX_STEPS_PER_FRAME);
    // Steps beyond the per-frame cap are dropped, not queued: a slow server must not
    // build an ever-growing debt that replays as a burst.
    this.accumulator = Math.min(this.accumulator - whole, 1);
    return whole;
  }
}

// Splits a due step count into HTTP-sized batches.
export function batches(count, cap = MAX_STEPS_PER_REQUEST) {
  const out = [];
  for (let left = Math.max(0, count | 0); left > 0; left -= cap) out.push(Math.min(left, cap));
  return out;
}

export function speedLabel(speed) { return speed === 'max' ? 'Max' : `${speed}×`; }
