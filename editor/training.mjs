import { chartPoints, trainingRows } from './analysis.mjs';

const metrics = [
  ['sps', 'Controls / second'], ['best_m', 'Nearest goal', ' m'], ['highest_landing_m', 'Highest landing', ' m'],
  ['frontier', 'Curriculum point'], ['archive_cells', 'Archive cells'], ['spawn_succ', 'Spawn wins'],
  ['rollout_s', 'Rollout', ' s'], ['optimize_s', 'Optimization', ' s'], ['cuda_peak_mib', 'Peak CUDA', ' MiB'],
  ['reached', 'Targets reached', '%'], ['died', 'Deaths', '%'], ['missed', 'Targets missed', '%'],
  ['seconds_per_target', 'Time per target', ' s'], ['stars', 'Stars in interval'], ['difficulty', 'Difficulty'],
];
function card(label, values, unit) {
  const box = document.createElement('article');
  const title = document.createElement('span'), number = document.createElement('strong');
  title.textContent = label;
  const factor = unit === '%' ? 100 : 1;
  const format = v => (v * factor).toLocaleString(undefined, { maximumFractionDigits: 3 }) + unit;
  number.textContent = format(values.at(-1));
  box.title = 'First ' + format(values[0]) + ' · Latest ' + number.textContent;
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg'), line = document.createElementNS(ns, 'polyline');
  svg.setAttribute('viewBox', '0 0 200 30');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('aria-hidden', 'true');
  line.setAttribute('points', chartPoints(values));
  svg.append(line);
  box.append(title, number, svg);
  return box;
}

export function setupTraining(panel) {
  const input = panel.querySelector('input'), status = panel.querySelector('output');
  const cards = panel.querySelector('.training-charts'), follow = panel.querySelector('#training-follow');
  function show(rows, name) {
    const last = rows.at(-1);
    status.textContent = [name, 'Update ' + last.update, last.phase,
      (last.transitions ?? last.controls)?.toLocaleString() + ' controls'].filter(Boolean).join('  ·  ');
    const plots = [];
    for (const [key, label, unit = ''] of metrics) {
      const values = rows.map(row => row[key]).filter(Number.isFinite);
      if (values.length) plots.push(card(label, values, unit));
    }
    cards.replaceChildren(...plots);
  }
  let active = false, version = 0, busy = false;
  function toggle(value) {
    active = value;
    version++;
    follow.textContent = active ? 'Pause updates' : 'Follow run';
    follow.classList.toggle('active', active);
  }
  async function poll() {
    if (!active || busy || panel.hidden || document.hidden) return;
    busy = true;
    const token = version;
    try {
      const response = await fetch('/api/training');
      const data = await response.json();
      if (token !== version) return;
      if (!response.ok) throw Error(data.error);
      show(trainingRows(JSON.stringify(data.rows)), data.name);
    } catch (error) {
      if (token === version) status.textContent = error.message;
    } finally { busy = false; }
  }
  follow.onclick = () => { toggle(!active); poll(); };
  panel.querySelector('#training-open').onclick = () => input.click();
  input.onchange = async () => {
    const file = input.files[0];
    if (!file) return;
    toggle(false);
    const token = version;
    input.value = '';
    try {
      const rows = trainingRows(await file.text());
      if (token === version) show(rows, file.name);
    } catch (error) {
      if (token === version) { status.textContent = error.message; cards.replaceChildren(); }
    }
  };
  setInterval(poll, 5000);
}
