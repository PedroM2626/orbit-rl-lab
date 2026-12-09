// Debounced live-reload scheduling. Edits made while the simulation runs ask for a
// reload; the reload is coalesced, held while a gizmo drag is in flight, and never
// overlaps an earlier one. Timer functions are injectable for tests.
export class Reloader {
  constructor(run, { delay = 140, setTimer = setTimeout, clearTimer = clearTimeout } = {}) {
    this.run = run; this.delay = delay; this.setTimer = setTimer; this.clearTimer = clearTimer;
    this.timer = null; this.holds = 0; this.running = false; this.again = false; this.enabled = true;
  }
  get pending() { return this.timer !== null || this.again; }
  request() {
    if (!this.enabled) { this.again = true; return; }
    this.#clear();
    const { setTimer } = this;                       // call unbound: native setTimeout rejects another `this`
    this.timer = setTimer(() => { this.timer = null; this.#fire(); }, this.delay);
  }
  hold() { this.holds++; }
  release() { this.holds = Math.max(0, this.holds - 1); if (this.holds === 0 && this.again) { this.again = false; this.request(); } }
  // Runs immediately (manual "Apply now"), even when auto reload is disabled.
  async flush() {
    this.#clear();
    this.again = false;
    await this.#fire(true);
  }
  cancel() { this.#clear(); this.again = false; }
  #clear() { if (this.timer !== null) { const { clearTimer } = this; clearTimer(this.timer); this.timer = null; } }
  async #fire(force = false) {
    if (this.holds > 0 && !force) { this.again = true; return; }
    if (this.running) { this.again = true; return; }
    this.running = true;
    try { await this.run(); }
    finally {
      this.running = false;
      if (this.again && this.holds === 0 && this.enabled) { this.again = false; this.request(); }
    }
  }
}
