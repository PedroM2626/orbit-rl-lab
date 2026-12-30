// The "Generate course" dialog and the "Can it be finished?" check. The work runs in tools/editor_courses.py;
// the server keeps its events and this file asks for them until it ends.
export const MODULES = { planetoid: 'Planets', mover_gauntlet: 'Moving platforms', gravity_flip: 'Tilted gravity', enemy_bridge: 'Enemy bridges', mixed_orbit: 'Orbits' };
const percent = value => `${Math.round(value * 100)}%`;

export function difficultyLabel(value) {
  return value < .2 ? 'Easy' : value < .45 ? 'Medium' : value < .7 ? 'Hard' : value < .9 ? 'Very hard' : 'Extreme';
}

// One line for a card. A search that found nothing never reads as "impossible".
export function shortReport(report) {
  if (!report) return 'Waiting to be measured…';
  if (report.status === 'completed') return `${difficultyLabel(report.difficulty)} · at most ${report.difficulty.toFixed(2)} · ${report.route_seconds.toFixed(1)} s route`;
  if (report.status === 'not_found') return `No route found · search covered ${percent(report.covered ?? 0)}`;
  return `Not measured: ${report.reason}`;
}

export function reportLines(report) {
  if (report.status !== 'completed') return [
    ['Result', report.status === 'not_found' ? 'No route found' : 'Not measured'],
    ...(report.status === 'not_found' ? [['Search covered', percent(report.covered ?? 0)], ['Meaning', 'Not proof that it is impossible']] : [['Why', report.reason]])];
  const jump = report.tightest_jump, part = report.hardest_section;
  return [['Result', 'Can be finished'], ['Difficulty', `At most ${report.difficulty.toFixed(2)} · ${difficultyLabel(report.difficulty)}`],
    ['Expected failures', report.expected_failures.toFixed(1)], ['Route', `${report.route_seconds.toFixed(1)} s · ${report.jumps.length} jumps`],
    ['Hardest section', `${percent(part.pass_rate)} pass`], ['Tightest jump', jump ? `${jump.window_ms} ms window` : 'No jumps']];
}

// Fits a plan view (x to the right, z down) in a width × height box; returns SVG-ready numbers.
export function planView(outline, width = 200, height = 90, margin = 6) {
  const { boxes, spawn, star } = outline, points = [spawn, star].filter(Boolean);
  const xs = [...boxes.flatMap(b => [b[0] - b[2], b[0] + b[2]]), ...points.map(p => p[0])];
  const zs = [...boxes.flatMap(b => [b[1] - b[3], b[1] + b[3]]), ...points.map(p => p[2])];
  if (!xs.length) return { rects: [], spawn: null, star: null };
  const low = list => list.reduce((a, b) => Math.min(a, b)), high = list => list.reduce((a, b) => Math.max(a, b));
  const x0 = low(xs), x1 = high(xs), z0 = low(zs), z1 = high(zs);
  const scale = Math.min((width - 2 * margin) / Math.max(x1 - x0, 1e-6), (height - 2 * margin) / Math.max(z1 - z0, 1e-6));
  const px = x => width / 2 + (x - (x0 + x1) / 2) * scale, pz = z => height / 2 + (z - (z0 + z1) / 2) * scale;
  const tops = boxes.map(b => b[4]), floor = tops.length ? low(tops) : 0, span = Math.max((tops.length ? high(tops) : 0) - floor, 1e-6);
  return {
    rects: boxes.map(b => ({ x: px(b[0] - b[2]), y: pz(b[1] - b[3]), width: Math.max(1, 2 * b[2] * scale), height: Math.max(1, 2 * b[3] * scale), shade: (b[4] - floor) / span, moves: b[5] })),
    spawn: spawn && [px(spawn[0]), pz(spawn[2])], star: star && [px(star[0]), pz(star[2])]
  };
}

// Which section of a generated course an object belongs to; -1 without one.
export function sectionOf(level, object) { return (level?.metadata?.sections || []).findIndex(section => section.ids.includes(object?.id)); }

export function routeText(frames) { return frames.map(frame => JSON.stringify(frame)).join('\n'); }

// Asks for a job's events until it ends. A later run of the same poller, or another job on the server, ends this one.
export function createPoller(api, path, { interval = 400, wait = ms => new Promise(done => setTimeout(done, ms)) } = {}) {
  let run = 0;
  return {
    async start(request, onUpdate) {
      const mine = ++run;
      let status = await api(path, { method: 'POST', body: JSON.stringify(request) });
      const id = status.id;
      while (mine === run && status.id === id) {
        onUpdate(status);
        if (!status.running) return status;
        await wait(interval);
        status = await api(path);
      }
      return null;
    },
    stop() { run += 1; return api(`${path}/stop`, { method: 'POST', body: '{}' }); }
  };
}

function drawPlan(outline) {
  const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg'), view = planView(outline);
  const add = (name, attributes) => { const node = document.createElementNS(ns, name); for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v); svg.append(node); };
  svg.setAttribute('viewBox', '0 0 200 90'); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Plan of the course');
  for (const r of view.rects) add('rect', { x: r.x, y: r.y, width: r.width, height: r.height, rx: 1, fill: r.moves ? '#ffc857' : `hsl(205 40% ${28 + 34 * r.shade}%)` });
  if (view.spawn) add('circle', { cx: view.spawn[0], cy: view.spawn[1], r: 3, fill: '#7ee7c7' });
  if (view.star) add('circle', { cx: view.star[0], cy: view.star[1], r: 3, fill: '#fff3a8', stroke: '#c98f00' });
  return svg;
}

export function createGenerateDialog({ api, current, onOpen }) {
  const $ = id => document.getElementById(id), dialog = $('generate-dialog'), poller = createPoller(api, '/api/generate');
  const say = (text, error = false) => { $('generate-message').textContent = text; $('generate-message').style.color = error ? '#ff9d9d' : ''; };
  let busy = false;
  for (const [id, label] of Object.entries(MODULES)) {
    const node = document.createElement('label'); node.className = 'check';
    node.append(Object.assign(document.createElement('input'), { type: 'checkbox', value: id, checked: true }), ` ${label}`);
    $('generate-modules').append(node);
  }
  const showKind = () => { $('generate-gravity').hidden = $('generate-kind').value !== 'gravity'; };
  const setBusy = value => { busy = value; $('generate-make').textContent = value ? 'Stop' : 'Generate'; };
  $('generate-kind').addEventListener('change', showKind);
  const showDifficulty = () => { $('generate-difficulty-value').textContent = Number($('generate-difficulty').value).toFixed(2); };
  $('generate-difficulty').addEventListener('input', showDifficulty);
  $('generate-close').addEventListener('click', () => dialog.close());
  $('generate-next').addEventListener('click', () => { $('generate-seed').value = Number($('generate-seed').value) + Number($('generate-count').value); });

  function show({ events, running, error, stopped }) {
    running &&= !stopped; // a stopped process may need a moment to end
    const reports = new Map(events.filter(e => e.type === 'measured').map(e => [e.index, e.report]));
    const cards = events.filter(e => e.type === 'candidate');
    // Keep existing cards so a click is not lost to a redraw.
    for (const card of cards) {
      let node = $('generate-list').querySelector(`[data-index="${card.index}"]`);
      if (!node) {
        node = document.createElement('article'); node.dataset.index = card.index;
        const open = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Open in editor' });
        open.addEventListener('click', async () => {
          try { if (await onOpen(await api(`/api/generate/${card.index}`), card.seed)) dialog.close(); } catch (problem) { say(problem.message, true); }
        });
        node.append(drawPlan(card.outline), Object.assign(document.createElement('strong'), { textContent: `Seed ${card.seed}` }), document.createElement('span'), open);
        $('generate-list').append(node);
      }
      const report = reports.get(card.index);
      node.querySelector('span').textContent = !report && !running ? 'Not measured' : shortReport(report);
      node.dataset.status = report?.status || 'waiting';
    }
    if (error) say(error, true);
    else if (running) say(cards.length ? `Measured ${reports.size} of ${cards.length}. You can open one already.` : 'Generating…');
    else say(stopped ? 'Stopped.' : 'Done. Yellow parts move; the green dot is the start.');
  }

  dialog.querySelector('form').addEventListener('submit', async event => {
    event.preventDefault();
    if (busy) { setBusy(false); try { show(await poller.stop()); } catch (problem) { say(problem.message, true); } return; }
    const kind = $('generate-kind').value;
    const modules = [...$('generate-modules').querySelectorAll('input:checked')].map(input => input.value);
    if (kind === 'gravity' && !modules.length) { say('Choose at least one kind of section.', true); return; }
    $('generate-list').replaceChildren(); setBusy(true); say('Generating…');
    let ended = true;
    try {
      ended = await poller.start({ kind, seed: Number($('generate-seed').value), difficulty: Number($('generate-difficulty').value), count: Number($('generate-count').value),
        segments: Number($('generate-segments').value), modules, ...(kind === 'escalate' ? current() : {}) }, show);
    } catch (problem) { say(problem.message, true); }
    if (ended) setBusy(false);
  });
  showKind(); showDifficulty();
  return { open() { dialog.showModal(); } };
}
