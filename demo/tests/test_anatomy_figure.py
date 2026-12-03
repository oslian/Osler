"""The anatomy figure, executed rather than grepped.

The monitoring rail, the printed report and the drug view all draw the same figure
from the same `buildAnatomy()`. Its organ buttons carry every state, and the 3D scene
only draws what they say, so the buttons are what is tested here: `anatomy.js` runs
under Node against a small document shim. The scene module is not copied next to it,
so its import fails exactly as it would without WebGL or the three.js CDN, and the
figure has to stay complete without it. Node is not part of the demo's runtime;
without it these tests skip with a reason.
"""

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from oslian_demo.config import CSS_DIR, JS_DIR

NODE = shutil.which("node")
STREAM_JS = JS_DIR / "stream"
STREAM_CSS = (CSS_DIR / "stream.css").read_text(encoding="utf-8")

SHIM = r"""
/* The smallest HTML document the figure needs: elements with attributes, a class
 * list, children, listeners that can be fired, focus, and an id lookup. */
class El {
  constructor(tag) {
    this.tagName = tag; this.attrs = {}; this.children = []; this.parentNode = null; this.listeners = {};
    this.textContent = ''; this.title = ''; this.hidden = false; this.style = {};
    const self = this;
    this.classList = {
      add: (...c) => { self.className = [...new Set([...self.classes(), ...c])].join(' '); },
      remove: (...c) => { self.className = self.classes().filter((x) => !c.includes(x)).join(' '); },
      contains: (c) => self.classes().includes(c),
    };
  }
  get className() { return this.attrs.class || ''; }
  set className(v) { this.attrs.class = String(v); }
  classes() { return this.className.split(/\s+/).filter(Boolean); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  get id() { return this.attrs.id || ''; }
  get isConnected() { let n = this; while (n.parentNode) n = n.parentNode; return n === globalThis.document.body; }
  appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
  append(...cs) { cs.forEach((c) => this.appendChild(c)); }
  prepend(c) { c.parentNode = this; this.children.unshift(c); }
  remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this); this.parentNode = null; }
  replaceChildren(...cs) { this.children.forEach((c) => { c.parentNode = null; }); this.children = []; this.append(...cs); }
  set innerHTML(v) { this.replaceChildren(); }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  fire(type, event = {}) { (this.listeners[type] || []).forEach((fn) => fn({ preventDefault() {}, ...event })); }
  focus() { globalThis.document.activeElement = this; this.fire('focus'); }
  descendants() { return this.children.flatMap((c) => [c, ...c.descendants()]); }
}
const body = new El('body');
globalThis.document = { body, activeElement: null, createElement: (tag) => new El(tag) };
globalThis.timers = [];
globalThis.setTimeout = (fn) => { globalThis.timers.push(fn); return globalThis.timers.length; };
globalThis.clearTimeout = () => {};
export { El, body };
"""

PROBE = r"""
import { El, body } from './shim.mjs';
import { buildAnatomy } from './anatomy.js';

const organs = [
  { id: 'kidneys', label: 'Kidneys' }, { id: 'heart', label: 'Heart' },
  { id: 'lungs', label: 'Lungs' }, { id: 'thyroid', label: 'Thyroid' },
];
const attention = {
  kidneys: { state: 'abnormal', abnormal: 2, projected: 1, fresh: false },
  heart: { state: 'projected', abnormal: 0, projected: 1, fresh: false },
  lungs: { state: 'new', abnormal: 0, projected: 0, fresh: true },
};
const streamNow = '2026-03-15T12:00:00.000Z';
const restored = { lungs: { at: '2026-03-15T11:00:00.000Z', sequence: 4, restored: 'snapshot' } };
const live = { heart: { at: '2026-03-15T11:30:00.000Z', sequence: 9 } };

const hostA = body.appendChild(new El('div'));
const hostB = body.appendChild(new El('div'));
const picked = [];
const a = buildAnatomy(hostA, organs, (id) => picked.push(id));
const b = buildAnatomy(hostB, organs, () => {});
const buttons = (host) => host.descendants().filter((e) => e.tagName === 'button' && e.getAttribute('data-organ'));
const describe = (figure, host) => ({
  id: figure.id,
  rootId: host.children[0] ? host.children[0].id : null,
  states: Object.fromEntries(buttons(host).map((x) => [x.getAttribute('data-organ'), x.className])),
  labels: buttons(host).map((x) => x.getAttribute('aria-label')),
  pressed: buttons(host).filter((x) => x.getAttribute('aria-pressed') === 'true').map((x) => x.getAttribute('data-organ')),
  status: (host.descendants().find((e) => e.attrs.class === 'anatomy-status') || {}).textContent || null,
});

const out = {};
a.update({ selected: 'kidneys', byOrgan: { kidneys: { signals: 3, cells: 2 } }, organEvents: restored, streamNow,
  frozen: false, paused: true, attention });
b.update({ selected: null, byOrgan: {}, organEvents: restored, streamNow, frozen: true, paused: true, attention });
// let the scene import fail, as it does without WebGL or the CDN
for (let i = 0; i < 50 && describe(a, hostA).status === 'Loading the 3D body…'; i++) await new Promise((r) => setImmediate(r));
out.a = describe(a, hostA);
out.b = describe(b, hostB);
const ids = body.descendants().map((e) => e.id).filter(Boolean);
out.ids = { total: ids.length, unique: new Set(ids).size };

// a click and the arrow keys reach the organ buttons
const [kidneyButton, heartButton] = buttons(hostA);
kidneyButton.fire('click');
kidneyButton.fire('keydown', { key: 'ArrowDown' });
out.picked = picked;
out.focused = document.activeElement.getAttribute('data-organ');

// a live event pulses once, with one timer for the organ; a restored one never does
const before = globalThis.timers.length;
a.update({ selected: null, byOrgan: {}, organEvents: { ...restored, ...live }, streamNow, frozen: false, paused: false, attention: {} });
out.pulse = { timers: globalThis.timers.length - before, heart: buttons(hostA)[1].className, lungs: buttons(hostA)[2].className };
a.update({ selected: null, byOrgan: {}, organEvents: { ...restored, ...live }, streamNow, frozen: false, paused: false, attention: {} });
out.pulseAgain = globalThis.timers.length - before;

// the prescribing view: a fixed marking replaces every stream state
a.mark({ kidneys: { tone: 'danger', text: 'now: creatinine high' }, heart: { tone: 'amber', text: 'may change: heart rate up' } });
out.marked = describe(a, hostA);

// removing one figure leaves the other whole
a.destroy();
out.afterDestroy = { firstEmpty: hostA.children.length === 0, second: describe(b, hostB) };
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(NODE, "node is not on PATH; the anatomy figure cannot be executed here")
class AnatomyFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="oslian-anatomy-")
        shutil.copy(STREAM_JS / "anatomy.js", Path(cls.tmp) / "anatomy.js")
        (Path(cls.tmp) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
        (Path(cls.tmp) / "shim.mjs").write_text(SHIM, encoding="utf-8")
        (Path(cls.tmp) / "probe.mjs").write_text(PROBE, encoding="utf-8")
        run = subprocess.run([NODE, "probe.mjs"], cwd=cls.tmp, capture_output=True, text=True,
                             encoding="utf-8", timeout=60)
        assert run.returncode == 0, run.stderr
        cls.out = json.loads(run.stdout)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_each_figure_has_its_own_id_and_none_repeats(self):
        self.assertNotEqual(self.out["a"]["id"], self.out["b"]["id"])
        self.assertEqual(self.out["a"]["rootId"], self.out["a"]["id"])
        self.assertEqual(self.out["ids"]["total"], self.out["ids"]["unique"])

    def test_each_state_reaches_the_button_and_its_name(self):
        a = self.out["a"]["states"]
        self.assertIn("state-abnormal", a["kidneys"])
        self.assertIn("selected", a["kidneys"])                 # selected and abnormal at once
        self.assertIn("state-projected", a["heart"])
        self.assertIn("state-active", a["lungs"])                # the stream's own event clock
        self.assertNotIn("state", a["thyroid"])
        self.assertEqual(self.out["a"]["pressed"], ["kidneys"])
        labels = self.out["a"]["labels"]
        self.assertTrue(any(l.startswith("Kidneys: 3 observed signals, 2 forecast cells, 2 observed results outside")
                            for l in labels), labels)
        self.assertTrue(any("projected outside supplied range" in l for l in labels))
        self.assertIn("frozen", self.out["b"]["states"]["kidneys"])

    def test_without_the_3d_scene_the_figure_says_so_and_keeps_working(self):
        self.assertEqual(self.out["a"]["status"],
                         "The 3D body could not be loaded; the organ list beside it is complete.")
        self.assertEqual(self.out["picked"], ["kidneys"])
        self.assertEqual(self.out["focused"], "heart")

    def test_a_live_event_pulses_once_and_a_restored_one_never(self):
        self.assertEqual(self.out["pulse"]["timers"], 1)
        self.assertIn("pulse", self.out["pulse"]["heart"])
        self.assertNotIn("pulse", self.out["pulse"]["lungs"])
        self.assertEqual(self.out["pulseAgain"], 1, "the same event does not pulse twice")

    def test_a_fixed_marking_replaces_the_stream_states(self):
        marked = self.out["marked"]["states"]
        self.assertEqual(marked["kidneys"], "organ-hit mark-danger")
        self.assertEqual(marked["heart"], "organ-hit mark-amber")
        self.assertEqual(marked["lungs"], "organ-hit")
        self.assertIn("Kidneys: now: creatinine high", self.out["marked"]["labels"])

    def test_removing_one_figure_leaves_the_other_whole(self):
        self.assertTrue(self.out["afterDestroy"]["firstEmpty"])
        self.assertIn("state-abnormal", self.out["afterDestroy"]["second"]["states"]["kidneys"])


class AnatomyStyleScopeTests(unittest.TestCase):
    """The figure carries its own layout, so it looks the same wherever it is mounted."""

    def test_every_figure_rule_is_scoped_to_the_figure(self):
        declarations = re.sub(r"/\*.*?\*/", "", STREAM_CSS, flags=re.S)
        for selector in (".organ-hit", ".organ-buttons", ".organ-pill", ".anatomy-stage", ".anatomy-turns",
                         ".anatomy-credit", ".anatomy-status"):
            for line in declarations.splitlines():
                if selector in line and "{" in line and not line.lstrip().startswith((".rail", ".report", ".stream-main")):
                    self.assertIn(".anatomy-figure", line, f"{selector} is styled without naming the figure: {line.strip()[:110]}")
        for line in (l for l in declarations.splitlines() if ".anatomy-host" in l and "{" in l):
            self.assertNotRegex(line, r"\b(fill|filter|opacity)\s*:", f"appearance left on the container: {line.strip()[:110]}")

    def test_the_organ_buttons_stay_reachable_but_out_of_sight(self):
        rule = re.search(r"\.anatomy-figure \.organ-buttons \{([^}]*)\}", STREAM_CSS).group(1)
        self.assertIn("clip-path: inset(50%)", rule)
        self.assertNotIn("display: none", rule)

    def test_the_figure_is_never_hidden_when_printed_and_keeps_a_printable_size(self):
        printed = STREAM_CSS[STREAM_CSS.index("@media print"):]
        self.assertNotRegex(printed, r"\.anatomy-figure[^{]*\{[^}]*display:\s*none")
        self.assertNotRegex(printed, r"\.report-figure[^{]*\{[^}]*display:\s*none")
        self.assertRegex(printed, r"\.report-figure \.anatomy-stage \{[^}]*height")


if __name__ == "__main__":
    unittest.main()
