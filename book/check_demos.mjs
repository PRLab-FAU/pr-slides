// Headless smoke test for the demos of the companion book (node, no dependencies):
//   node book/check_demos.mjs                 # all demos
//   node book/check_demos.mjs 09_perceptron   # the demos of one chapter
// Every demo is mounted into a fake DOM with a recording canvas; then every button is clicked, every slider is moved to
// its minimum, middle and maximum, every select takes each option and every checkbox is toggled. Reported: exceptions
// and drawing calls with NaN / infinite coordinates. It cannot judge how a demo looks.
import { readdirSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
let problems = [];
const warnings = [];
let current = '';

// ---------------------------------------------------------------- fake DOM
class Elem {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.listeners = {}; this.attrs = {}; this.style = {};
    this.dataset = {}; this.textContent = ''; this.innerHTML = ''; this.value = ''; this.checked = false; this.className = '';
    const cls = new Set();
    this.classList = { add: (...c) => c.forEach((x) => cls.add(x)), remove: (...c) => c.forEach((x) => cls.delete(x)),
      contains: (c) => cls.has(c), toggle: (c) => (cls.has(c) ? cls.delete(c) : cls.add(c)) };
    this.width = 300; this.height = 150;
  }
  append(...c) {
    for (const x of c) {
      if (typeof x !== 'object') continue;
      this.children.push(x);
      // a <select> takes the value of its first option, or of the option marked selected (as a browser does)
      if (this.tagName === 'SELECT' && x.tagName === 'OPTION') {
        const v = x.attrs.value ?? x.value;
        if (x._sel || this.children.filter((o) => o.tagName === 'OPTION').length === 1) this.value = v;
      }
    }
  }
  appendChild(c) { this.children.push(c); return c; }
  prepend(...c) { this.children.unshift(...c.filter((x) => typeof x === 'object')); }
  remove() {}
  replaceChildren(...c) { this.children = c.filter((x) => typeof x === 'object'); }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'value') this.value = String(v); if (k in { min: 1, max: 1, step: 1, type: 1 }) this[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  removeEventListener() {}
  dispatch(t, extra = {}) { for (const f of this.listeners[t] || []) f({ preventDefault() {}, stopPropagation() {}, target: this, pointerId: 1, ...extra }); }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return { left: 0, top: 0, width: parseFloat(this.style.width) || 400, height: 300 }; }
  setPointerCapture() {} releasePointerCapture() {}
  focus() {}
  getContext() { return ctx; }
  get offsetWidth() { return 400; }
  get clientWidth() { return 400; }
  get options() { return this.children.filter((c) => c.tagName === 'OPTION'); }
  set selected(v) { this._sel = v; }
}
const check = (name, args) => {
  for (const a of args) if (typeof a === 'number' && !Number.isFinite(a)) { problems.push(`${current}: ${name}(${args.map(String).join(', ')})`); return; }
};
const ctx = new Proxy({}, {
  get(_, prop) {
    if (prop === 'measureText') return (s) => ({ width: String(s).length * 6 });
    if (prop === 'createLinearGradient' || prop === 'createRadialGradient') return () => ({ addColorStop() {} });
    if (prop === 'getImageData' || prop === 'createImageData') return (x, y, w = 1, h = 1) => ({ data: new Uint8ClampedArray(Math.max(1, w * h * 4)), width: w, height: h });
    if (prop === 'canvas') return new Elem('canvas');
    if (prop === 'getLineDash') return () => [];
    return (...args) => { check(String(prop), args); };
  },
  set() { return true; },
});
const all = [];
globalThis.document = {
  createElement: (t) => { const e = new Elem(t); all.push(e); return e; },
  createElementNS: (_, t) => { const e = new Elem(t); all.push(e); return e; },
  createTextNode: (s) => ({ textContent: s }),
  querySelector: () => null, querySelectorAll: () => [], readyState: 'complete', addEventListener() {},
  body: new Elem('body'), documentElement: new Elem('html'),
};
globalThis.window = { devicePixelRatio: 1, addEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }) };
globalThis.requestAnimationFrame = () => 0;
globalThis.cancelAnimationFrame = () => {};
// timers: run an interval callback a few times synchronously, then stop
globalThis.setInterval = (f) => { for (let i = 0; i < 5; i++) f(); return 1; };
globalThis.clearInterval = () => {};
globalThis.setTimeout = (f) => { f(); return 1; };
globalThis.clearTimeout = () => {};
globalThis.performance ||= { now: () => Date.now() };

// ---------------------------------------------------------------- run
const PR = await import(pathToFileURL(join(here, 'assets', 'prdemo.js')).href);
const demoDir = join(here, 'demos');
const chapters = process.argv.slice(2).length ? process.argv.slice(2) : readdirSync(demoDir);
let count = 0;
for (const ch of chapters) {
  const dir = join(demoDir, ch);
  if (!existsSync(dir)) { problems.push(`${ch}: no directory book/demos/${ch}`); continue; }
  for (const f of readdirSync(dir).filter((x) => x.endsWith('.js'))) {
    current = `${ch}/${f}`; all.length = 0; count++;
    const t0 = Date.now();
    try {
      const mod = await import(pathToFileURL(join(dir, f)).href);
      if (typeof mod.mount !== 'function') { problems.push(`${current}: no exported mount(el, PR)`); continue; }
      const el = new Elem('div');
      await mod.mount(el, PR);
      const elems = [...all];
      for (const e of elems.filter((x) => x.tagName === 'INPUT' && x.type === 'range')) {
        // a browser snaps a range input to min + k * step
        const lo = Number(e.min || 0), hi = Number(e.max || 100), st = Number(e.step) || 1;
        const mid = lo + Math.round((hi - lo) / 2 / st) * st;
        for (const v of [lo, mid, hi]) { e.value = String(+v.toFixed(10)); e.dispatch('input'); e.dispatch('change'); }
      }
      for (const e of elems.filter((x) => x.tagName === 'SELECT')) {
        for (const o of e.options) { e.value = o.attrs.value ?? o.value; e.dispatch('change'); }
      }
      for (const e of elems.filter((x) => x.tagName === 'INPUT' && x.type === 'checkbox')) { e.checked = !e.checked; e.dispatch('change'); e.checked = !e.checked; e.dispatch('change'); }
      for (const e of elems.filter((x) => x.tagName === 'BUTTON')) e.dispatch('click');
      for (const c of elems.filter((x) => x.tagName === 'CANVAS')) {     // a click and a drag in the middle of each canvas
        c.dispatch('pointerdown', { clientX: 200, clientY: 150 }); c.dispatch('pointermove', { clientX: 210, clientY: 160 }); c.dispatch('pointerup');
      }
    } catch (err) {
      problems.push(`${current}: ${err && err.stack ? err.stack.split('\n').slice(0, 3).join(' | ') : err}`);
    }
    const ms = Date.now() - t0;
    // timing depends on the machine (CI runners are slower): report, but do not fail
    if (ms > 4000) warnings.push(`${current}: slow (${ms} ms for mount + all interactions)`);
  }
}
const unique = [...new Set(problems)];
console.log(`${count} demos checked, ${unique.length} problem(s)`);
for (const p of unique.slice(0, 60)) console.log('  ' + p);
for (const w of warnings) console.log('  warning: ' + w);
process.exit(unique.length ? 1 : 0);
