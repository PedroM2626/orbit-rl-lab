// The "Join stages" dialog: an ordered list of stages of any game, made into one course by tools/join_stages.py.
export const GAMES = { mario64: 'Mario 64', mario64_ds: 'Mario 64 DS', sunshine: 'Sunshine', galaxy: 'Galaxy' };

// The stages by game, in the order of GAMES; playable copies under active/ come after the originals.
export function groupStages(levels) {
  return Object.entries(GAMES).map(([game, label]) => ({ game, label, levels: levels.filter(l => l.joinable && l.game === game)
    .sort((a, b) => a.file.includes('/') - b.file.includes('/') || a.name.localeCompare(b.name)) })).filter(g => g.levels.length);
}
export function moved(list, from, by) {
  const to = from + by;
  if (to < 0 || to >= list.length) return list;
  const out = [...list]; [out[from], out[to]] = [out[to], out[from]];
  return out;
}

export function createJoinDialog({ api, onJoined }) {
  const $ = id => document.getElementById(id), dialog = $('join-dialog');
  let levels = [], stages = [], body = null, next = 0;
  const option = (value, textContent) => Object.assign(document.createElement('option'), { value, textContent });
  const button = (textContent, title, act) => { const b = Object.assign(document.createElement('button'), { type: 'button', textContent, title }); b.addEventListener('click', act); return b; };
  const say = (text, error = false) => { $('join-message').textContent = text; $('join-message').style.color = error ? '#ff9d9d' : ''; };
  const chosen = () => levels.find(l => l.file === $('join-level').value);

  function showVariants() { const level = chosen(); if (!level) return; $('join-variant').replaceChildren(...level.variants.map(v => option(v.id, v.name))); $('join-variant').value = level.variant || level.variants[0]?.id || ''; }
  function show() {
    if (!stages.some(s => s.key === body)) body = stages[0]?.key ?? null;
    $('join-list').replaceChildren(...stages.map((stage, i) => {
      const li = document.createElement('li'), row = document.createElement('div');
      row.append(Object.assign(document.createElement('span'), { textContent: `${GAMES[stage.game]} · ${stage.name} · ${stage.mission}` }),
        button('↑', 'Earlier', () => { stages = moved(stages, i, -1); show(); }), button('↓', 'Later', () => { stages = moved(stages, i, 1); show(); }),
        button('✕', 'Remove', () => { stages = stages.filter(s => s !== stage); show(); }));
      li.append(row); return li;
    }));
    $('join-body').replaceChildren(...stages.map(s => option(String(s.key), `${GAMES[s.game]}, as in ${s.name}`)));
    $('join-body').value = String(body); $('join-make').disabled = stages.length < 2;
  }

  $('join-level').addEventListener('change', showVariants);
  $('join-body').addEventListener('change', event => { body = Number(event.target.value); });
  $('join-close').addEventListener('click', () => dialog.close());
  $('join-add').addEventListener('click', () => {
    const level = chosen(); if (!level) return;
    const variant = $('join-variant').value;
    stages.push({ key: next++, file: level.file, game: level.game, name: level.name, variant, mission: level.variants.find(v => v.id === variant)?.name || variant });
    say(''); show();
  });
  dialog.querySelector('form').addEventListener('submit', async event => {
    event.preventDefault();
    $('join-make').disabled = true; say('Joining…');
    try {
      const made = await api('/api/join', { method: 'POST', body: JSON.stringify({ name: $('join-name').value, body: stages.findIndex(s => s.key === body), replace: $('join-replace').checked, stages: stages.map(({ file, variant }) => ({ file, variant })) }) });
      await onJoined(made.file, made.stages);
      say(''); dialog.close();
    } catch (error) { say(error.message, true); } finally { $('join-make').disabled = stages.length < 2; }
  });
  return {
    setLevels(list) {
      levels = list;
      $('join-level').replaceChildren(...groupStages(list).map(group => { const node = Object.assign(document.createElement('optgroup'), { label: group.label }); node.append(...group.levels.map(l => option(l.file, l.name))); return node; }));
      showVariants(); show();
    },
    open() { say(''); show(); dialog.showModal(); }
  };
}
