/* The anatomy figure: a 3D body (BodyParts3D, drawn by anatomy-scene.js) with one
 * button per canonical organ.
 *
 * The figure has two layers. The organ buttons are plain DOM, built at once: they
 * carry each organ's state as classes and say it in their accessible names, and
 * they are what the keyboard and the tests use. The 3D scene is loaded after them
 * and only draws what the buttons already say; if WebGL or the three.js CDN is not
 * available the figure says so and the buttons keep working.
 *
 * Which source meshes stand for which organ is decided once, at build time, in
 * scripts/build_anatomy_3d.py. This module never computes a position of its own.
 * An organ the model cannot draw (the thyroid) keeps its button, marked as such:
 * its events are still carried and counted, and the figure says nothing it cannot
 * draw honestly.
 *
 * States. `danger` (deep red): a current observed result on this organ is outside
 * the interval its own observation supplied. `amber`: a model forecast leaving
 * that interval. `teal`: new data, a pulse on the stream's own clock. One state at
 * a time, worst first; a selected organ keeps whichever it has. */

/* How long an organ stays lit after the observation that touched it, measured on
 * the stream's own clinical clock. Replay is therefore reproducible: the same
 * event sequence lights the same organs at the same stream position, whatever
 * the wall clock is doing. */
const ACTIVE_HOURS = 2;

/* Pulse length. Cosmetic: it decides how long the flourish lasts, never which
 * organ is lit. */
const PULSE_MS = 900;

const STATE_TONE = { 'state-abnormal': 'danger', 'state-projected': 'amber', 'state-active': 'teal' };

let figureSeq = 0;

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text != null) node.textContent = text;
  return node;
}

/** options.still: draw once and keep a picture instead of a live scene (the printed report). */
export function buildAnatomy(host, organs, onSelect, options = {}) {
  host.innerHTML = '';
  const id = `anatomy-${++figureSeq}`;
  const root = el('div', { class: 'anatomy-figure', id, role: 'group',
    'aria-label': 'Interactive anatomy. Organs are buttons; arrow keys move between them, Enter selects.' });
  const stage = el('div', { class: 'anatomy-stage' });
  const pill = el('div', { class: 'organ-pill', 'aria-hidden': 'true', hidden: '' });
  const status = el('p', { class: 'anatomy-status' }, 'Loading the 3D body…');
  stage.append(pill, status);
  const turns = el('div', { class: 'anatomy-turns' });
  const list = el('div', { class: 'organ-buttons', role: 'toolbar', 'aria-label': 'Organs' });
  const credit = el('p', { class: 'anatomy-credit' });
  root.append(stage, turns, list, credit);
  host.appendChild(root);

  const nodes = {};
  const order = organs.map((o) => o.id);
  let selected = null;
  let summary = {};
  const seen = {};
  let scene = null;
  let styles = {};

  organs.forEach((organ) => {
    const button = el('button', { type: 'button', class: 'organ-hit', 'data-organ': organ.id,
      role: 'button', tabindex: '0', 'aria-pressed': 'false', 'aria-label': organ.label }, organ.label);
    button.addEventListener('click', () => onSelect(organ.id));
    button.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') { e.preventDefault(); step(organ.id, 1); }
      else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') { e.preventDefault(); step(organ.id, -1); }
    });
    button.addEventListener('mouseenter', () => showPill(organ.id));
    button.addEventListener('mouseleave', () => showPill(null));
    button.addEventListener('focus', () => showPill(organ.id));
    button.addEventListener('blur', () => showPill(null));
    list.appendChild(button);
    nodes[organ.id] = { button, label: organ.label, missing: false, note: null, text: '', pulseTimer: 0 };
  });

  function step(organId, by) {
    const next = nodes[order[(order.indexOf(organId) + by + order.length) % order.length]];
    if (next) next.button.focus();
  }

  function showPill(organId, x, y) {
    const target = organId || selected;
    const node = target && nodes[target];
    const at = node && scene && !node.missing ? (x != null ? { x, y } : scene.place(target)) : null;
    if (!at) { pill.hidden = true; return; }
    pill.textContent = node.text || node.label;
    pill.style.left = `${Math.round(at.x)}px`;
    pill.style.top = `${Math.round(at.y)}px`;
    pill.hidden = false;
  }

  // the scene draws the buttons' own states; nothing is decided twice
  function paint(pulses = []) {
    styles = {};
    Object.entries(nodes).forEach(([organId, node]) => {
      const cls = node.button.className.split(' ');
      const tone = cls.map((c) => STATE_TONE[c] || (c.startsWith('mark-') ? c.slice(5) : null)).find(Boolean) || null;
      styles[organId] = { tone, selected: organId === selected, pulse: pulses.includes(organId) };
    });
    if (scene) scene.paint(styles);
  }

  function describe(node, text) {
    node.text = text;
    node.button.setAttribute('aria-label', text);
    node.button.title = text;
  }

  import('./anatomy-scene.js')
    .then(({ createScene }) => createScene(stage, {
      onPick: (organId) => { if (organId) onSelect(organId); },
      onHover: (organId, x, y) => showPill(organId, x, y),
      onView: () => showPill(null),
    }))
    .then((built) => {
      if (!root.isConnected) { built.destroy(); return; }
      scene = built;
      status.remove();
      credit.textContent = `Anatomy: ${built.credit}.`;
      for (const m of built.missing) {
        const node = nodes[m.id];
        if (!node) continue;
        node.missing = true;
        node.button.classList.add('missing');
        describe(node, `${node.text || node.label}, not in the 3D model`);
      }
      Object.entries(built.notes).forEach(([organId, note]) => { if (nodes[organId]) nodes[organId].note = note; });
      if (options.still) {
        paint();
        requestAnimationFrame(() => requestAnimationFrame(() => {
          const img = el('img', { class: 'anatomy-still', alt: 'Anatomy overview' });
          img.src = built.snapshot();
          built.destroy();
          scene = null;
          stage.replaceChildren(img);
        }));
        return;
      }
      [['Front', 0], ['Left', 90], ['Back', 180], ['Right', -90]].forEach(([name, degrees]) => {
        const b = el('button', { type: 'button', class: 'turn' }, name);
        b.addEventListener('click', () => built.look(degrees));
        turns.appendChild(b);
      });
      paint();
    })
    .catch(() => {
      if (!root.isConnected) return;
      status.textContent = 'The 3D body could not be loaded; the organ list beside it is complete.';
    });

  return {
    nodes,
    order,
    id,
    /** Take the figure out of the document; nothing else on the page depends on it. */
    destroy() { if (scene) scene.destroy(); scene = null; host.innerHTML = ''; },
    /** A fixed marking with no stream behind it (the prescribing view). marks: organ id ->
     *  { tone: one of teal, amber, danger, text: what the label and the organ's accessible
     *  name say }. An organ not in marks is left unlit. */
    mark(marks) {
      summary = {};
      Object.entries(nodes).forEach(([organId, node]) => {
        const m = marks[organId];
        node.button.className = `organ-hit${m ? ` mark-${m.tone}` : ''}${node.missing ? ' missing' : ''}`;
        describe(node, `${node.label}${m ? `: ${m.text}` : ''}${node.missing ? ', not in the 3D model' : ''}`);
      });
      paint();
      showPill(null);
    },
    /** state: { selected, byOrgan, organEvents, streamNow, frozen, paused, attention }
     *  `attention` is organAttentionState() per organ id, computed once in the store.
     *  The figure draws it and decides nothing itself. */
    update(state) {
      selected = state.selected;
      summary = state.byOrgan || {};
      const events = state.organEvents || {};
      const nowMs = state.streamNow ? Date.parse(state.streamNow) : NaN;
      const pulses = [];
      Object.entries(nodes).forEach(([organId, node]) => {
        const info = summary[organId] || { signals: 0, cells: 0, boundaryCells: 0 };
        const ev = events[organId];
        const ageH = ev && !Number.isNaN(nowMs) ? (nowMs - Date.parse(ev.at)) / 3600000 : Infinity;
        const active = ev && ageH >= 0 && ageH <= ACTIVE_HOURS;
        const att = (state.attention || {})[organId] || null;
        const isSelected = state.selected === organId;
        const cls = ['organ-hit'];
        if (att && att.state === 'abnormal') cls.push('state-abnormal');
        else if (att && att.state === 'projected') cls.push('state-projected');
        else if (active) cls.push('state-active');
        if (state.frozen) cls.push('frozen');
        if (isSelected) cls.push('selected');
        if (node.missing) cls.push('missing');
        const says = !att ? ''
          : att.abnormal ? `, ${att.abnormal} observed result${att.abnormal === 1 ? '' : 's'} outside supplied range`
            : att.projected ? `, ${att.projected} forecast${att.projected === 1 ? '' : 's'} projected outside supplied range`
              : att.fresh ? ', new observation' : '';
        if (node.pulseTimer) cls.push('pulse');            // a pulse still running survives a redraw
        node.button.className = cls.join(' ');
        node.button.setAttribute('aria-pressed', isSelected ? 'true' : 'false');
        describe(node, `${node.label}: ${info.signals} observed signal${info.signals === 1 ? '' : 's'}, `
          + (info.cells ? `${info.cells} forecast cell${info.cells === 1 ? '' : 's'}` : 'no runtime cell')
          + says + (node.missing ? ', not in the 3D model' : ''));
        // the pulse is triggered by the event sequence, so replay repeats it exactly;
        // its duration is cosmetic and never decides which organ is lit.
        // Streamed state, the live head's snapshot and a historical run are three
        // separate sequence spaces, so they are keyed apart; restored state lights the
        // organ without replaying a pulse that already happened.
        const key = ev ? `${ev.restored || 'stream'}:${ev.sequence}` : null;
        if (key && seen[organId] !== key) {
          seen[organId] = key;
          if (!state.paused && active && !ev.restored) {
            // one timer per organ: a faster event cancels the timer still running for
            // this organ instead of stacking another
            clearTimeout(node.pulseTimer);
            node.button.classList.add('pulse');
            pulses.push(organId);
            node.pulseTimer = setTimeout(() => {
              node.pulseTimer = 0;
              node.button.classList.remove('pulse');
            }, PULSE_MS);
          }
        }
      });
      paint(pulses);
      showPill(null);
    },
  };
}
