// prdemo.js -- tiny, dependency-free helper library for the interactive demos of the
// Pattern Recognition companion book. Every demo is an ES module in book/demos/<chapter>/<name>.js
// that exports `mount(el, PR)`; the loader (prdemo-loader.js) imports it for each
// <div class="pr-demo" data-demo="<chapter>/<name>"></div> on a page and passes this library as PR.
//
// Contents: colors, seeded random numbers, small linear algebra, UI controls, a 2-D canvas plot
// (points, lines, arrows, contours, decision regions, dragging).

// ---------------------------------------------------------------- colors (FAU corporate design)
export const C = {
  blue: '#002f6c',      // FAUBlue
  base: '#41748d',      // TechDarkMetallic (slide BaseColor)
  light: '#779fb5',     // TechMetallic
  orange: '#e87722',    // PhilOrange
  green: '#43b02a',     // NatGreen
  darkgreen: '#228848',
  red: '#c8102e',       // RWRed
  yellow: '#ffb81c',
  med: '#00a3e0',
  gray: '#8a8a8a',
  lightgray: '#d9d9d9',
  black: '#222222',
};
// class colors: class 0 / +1 blue dots, class 1 / -1 orange squares (as on the slides)
export const CLASS = [C.base, C.orange, C.green, C.red, C.med, C.yellow];
export function alpha(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// ---------------------------------------------------------------- random numbers (reproducible)
export function rng(seed = 1) {
  let s = seed >>> 0;
  const next = () => {            // mulberry32
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const r = () => next();
  r.uniform = (a = 0, b = 1) => a + (b - a) * next();
  r.normal = (mu = 0, sigma = 1) => {
    let u = 0, v = 0;
    while (u === 0) u = next();
    v = next();
    return mu + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  r.int = (n) => Math.floor(next() * n);
  r.shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(next() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  // sample from N(mu, Sigma) in 2-D (Sigma = [[a,b],[b,c]])
  r.gauss2 = (mu, S) => {
    const l11 = Math.sqrt(S[0][0]), l21 = S[1][0] / l11, l22 = Math.sqrt(Math.max(S[1][1] - l21 * l21, 0));
    const z1 = r.normal(), z2 = r.normal();
    return [mu[0] + l11 * z1, mu[1] + l21 * z1 + l22 * z2];
  };
  return r;
}

// ---------------------------------------------------------------- linear algebra (small, dense)
export const la = {
  dot: (a, b) => a.reduce((s, ai, i) => s + ai * b[i], 0),
  add: (a, b) => a.map((ai, i) => ai + b[i]),
  sub: (a, b) => a.map((ai, i) => ai - b[i]),
  scale: (a, s) => a.map((ai) => ai * s),
  norm: (a, p = 2) => p === Infinity ? Math.max(...a.map(Math.abs)) : Math.pow(a.reduce((s, ai) => s + Math.pow(Math.abs(ai), p), 0), 1 / p),
  matvec: (A, x) => A.map((row) => la.dot(row, x)),
  matmul: (A, B) => A.map((row) => B[0].map((_, j) => row.reduce((s, aik, k) => s + aik * B[k][j], 0))),
  T: (A) => A[0].map((_, j) => A.map((row) => row[j])),
  eye: (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))),
  outer: (a, b) => a.map((ai) => b.map((bj) => ai * bj)),
  mean: (X) => X[0].map((_, j) => X.reduce((s, x) => s + x[j], 0) / X.length),
  // covariance (1/m) sum (x - mu)(x - mu)^T
  cov: (X, mu = la.mean(X)) => {
    const d = X[0].length, S = Array.from({ length: d }, () => new Array(d).fill(0));
    for (const x of X) for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) S[i][j] += (x[i] - mu[i]) * (x[j] - mu[j]);
    return S.map((row) => row.map((v) => v / X.length));
  },
  // solve A x = b (Gaussian elimination with partial pivoting); A is not modified
  solve: (A, b) => {
    const n = A.length, M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-14) throw new Error('singular matrix');
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) x[r] = (M[r][n] - M[r].slice(r + 1, n).reduce((s, v, k) => s + v * x[r + 1 + k], 0)) / M[r][r];
    return x;
  },
  inv: (A) => { const n = A.length, I = la.eye(n); return la.T(I.map((e) => la.solve(A, e))); },
  det2: (A) => A[0][0] * A[1][1] - A[0][1] * A[1][0],
  // eigen-decomposition of a symmetric matrix (Jacobi); returns {values (descending), vectors (columns)}
  eigSym: (A) => {
    const n = A.length, a = A.map((r) => [...r]), V = la.eye(n);
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i][j] * a[i][j];
      if (off < 1e-20) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
        }
      }
    }
    const idx = [...Array(n).keys()].sort((i, j) => a[j][j] - a[i][i]);
    return { values: idx.map((i) => a[i][i]), vectors: idx.map((i) => V.map((row) => row[i])) };
  },
};

// ---------------------------------------------------------------- math helpers
export const sigmoid = (z) => 1 / (1 + Math.exp(-z));
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
export function gaussPdf(x, mu, sigma) { return Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (Math.sqrt(2 * Math.PI) * sigma); }
export function gauss2Pdf(x, mu, S) {
  const d = [x[0] - mu[0], x[1] - mu[1]], det = la.det2(S);
  const Si = [[S[1][1] / det, -S[0][1] / det], [-S[1][0] / det, S[0][0] / det]];
  return Math.exp(-0.5 * la.dot(d, la.matvec(Si, d))) / (2 * Math.PI * Math.sqrt(det));
}
export const fmt = (v, digits = 3) => (Math.abs(v) < 1e-12 ? '0' : Number(v.toPrecision(digits)).toString());

// ---------------------------------------------------------------- UI
function h(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const c of children) e.append(c);
  return e;
}
export { h };

// Build the standard demo layout inside el: a stage (canvases) and a control panel.
// Returns {stage, controls, readout, caption}. All demos should use it for a consistent look.
export function layout(el, { title, caption } = {}) {
  el.classList.add('pr-demo-ready');
  el.innerHTML = '';
  if (title) el.append(h('div', { class: 'pr-demo-title' }, title));
  const stage = h('div', { class: 'pr-demo-stage' });
  const controls = h('div', { class: 'pr-demo-controls' });
  const readout = h('div', { class: 'pr-demo-readout' });
  el.append(stage, controls, readout);
  let cap = null;
  if (caption) { cap = h('div', { class: 'pr-demo-caption' }); cap.innerHTML = caption; el.append(cap); }
  return { stage, controls, readout, caption: cap };
}

// slider(parent, label, {min, max, step, value, format}, onChange) -> {get, set, el}
export function slider(parent, label, { min = 0, max = 1, step = 0.01, value = 0, format = (v) => fmt(v) } = {}, onChange = () => {}) {
  const input = h('input', { type: 'range', min, max, step, value });
  const val = h('span', { class: 'pr-val' }, format(+value));
  const wrap = h('label', { class: 'pr-slider' }, h('span', { class: 'pr-lab' }, label), input, val);
  input.addEventListener('input', () => { val.textContent = format(+input.value); onChange(+input.value); });
  parent.append(wrap);
  return { get: () => +input.value, set: (v) => { input.value = v; val.textContent = format(+v); }, el: wrap };
}
export function button(parent, label, onClick) {
  const b = h('button', { class: 'pr-btn', type: 'button' }, label);
  b.addEventListener('click', onClick);
  parent.append(b);
  return b;
}
export function select(parent, label, options, value, onChange = () => {}) {
  const s = h('select', {});
  for (const o of options) {
    const [v, t] = Array.isArray(o) ? o : [o, o];
    const opt = h('option', { value: v }, t);
    if (v === value) opt.selected = true;
    s.append(opt);
  }
  s.addEventListener('change', () => onChange(s.value));
  parent.append(h('label', { class: 'pr-select' }, h('span', { class: 'pr-lab' }, label), s));
  return { get: () => s.value, set: (v) => { s.value = v; }, el: s };
}
export function checkbox(parent, label, value, onChange = () => {}) {
  const c = h('input', { type: 'checkbox' });
  c.checked = !!value;
  c.addEventListener('change', () => onChange(c.checked));
  parent.append(h('label', { class: 'pr-check' }, c, ' ', label));
  return { get: () => c.checked, set: (v) => { c.checked = v; }, el: c };
}
// animation loop helper: start/stop a step function at a given interval (ms)
export function animator(step, ms = 400) {
  let id = null;
  return {
    start() { if (id === null) id = setInterval(() => { if (step() === false) this.stop(); }, ms); },
    stop() { if (id !== null) { clearInterval(id); id = null; } },
    get running() { return id !== null; },
  };
}

// ---------------------------------------------------------------- 2-D plot on a canvas
// new Plot(parent, {width, height, xlim:[a,b], ylim:[a,b], xlabel, ylabel, equal})
export class Plot {
  constructor(parent, { width = 420, height = 320, xlim = [-3, 3], ylim = [-3, 3], xlabel = '', ylabel = '', equal = false, margin = 34 } = {}) {
    this.W = width; this.H = height; this.m = margin;
    this.canvas = h('canvas', { class: 'pr-canvas' });
    this.canvas.style.width = width + 'px';
    this.canvas.style.maxWidth = '100%';
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = width * dpr; this.canvas.height = height * dpr;
    this.ctx = this.canvas.getContext('2d');
    this.ctx.scale(dpr, dpr);
    this.xlabel = xlabel; this.ylabel = ylabel;
    this.setLimits(xlim, ylim, equal);
    parent.append(this.canvas);
    this._drag = null; this.draggables = [];
    this._installPointer();
  }
  setLimits(xlim, ylim, equal = false) {
    this.xlim = [...xlim]; this.ylim = [...ylim];
    if (equal) {   // same scale on both axes
      const sx = (this.W - 2 * this.m) / (xlim[1] - xlim[0]), sy = (this.H - 2 * this.m) / (ylim[1] - ylim[0]);
      const s = Math.min(sx, sy), cx = (xlim[0] + xlim[1]) / 2, cy = (ylim[0] + ylim[1]) / 2;
      const hw = (this.W - 2 * this.m) / s / 2, hh = (this.H - 2 * this.m) / s / 2;
      this.xlim = [cx - hw, cx + hw]; this.ylim = [cy - hh, cy + hh];
    }
  }
  X(x) { return this.m + (x - this.xlim[0]) / (this.xlim[1] - this.xlim[0]) * (this.W - 2 * this.m); }
  Y(y) { return this.H - this.m - (y - this.ylim[0]) / (this.ylim[1] - this.ylim[0]) * (this.H - 2 * this.m); }
  invX(px) { return this.xlim[0] + (px - this.m) / (this.W - 2 * this.m) * (this.xlim[1] - this.xlim[0]); }
  invY(py) { return this.ylim[0] + (this.H - this.m - py) / (this.H - 2 * this.m) * (this.ylim[1] - this.ylim[0]); }
  clear() { this.ctx.clearRect(0, 0, this.W, this.H); return this; }
  // axes with ticks; opts {grid, xticks, yticks, origin} (origin: draw axes through 0)
  axes({ grid = true, origin = false, xticks = null, yticks = null } = {}) {
    const c = this.ctx, [x0, x1] = this.xlim, [y0, y1] = this.ylim;
    // tick step 1, 2 or 5 x 10^n, chosen so that labels are at least minPx pixels apart (small plots get fewer ticks)
    const ticks = (a, b, px, minPx) => {
      const span = b - a; if (!(span > 0)) return [];
      const maxN = Math.max(2, Math.floor(px / minPx));
      let s = Math.pow(10, Math.floor(Math.log10(span / maxN)));
      for (const m of [1, 2, 5, 10]) { if (span / (s * m) <= maxN) { s *= m; break; } }
      const out = []; for (let t = Math.ceil(a / s - 1e-9) * s; t <= b + 1e-9; t += s) out.push(+t.toFixed(10)); return out;
    };
    const xt = xticks || ticks(x0, x1, this.W - 2 * this.m, 48), yt = yticks || ticks(y0, y1, this.H - 2 * this.m, 24);
    c.save(); c.font = '11px sans-serif'; c.fillStyle = C.gray; c.strokeStyle = '#eee'; c.lineWidth = 1;
    if (grid) { for (const t of xt) { c.beginPath(); c.moveTo(this.X(t), this.Y(y0)); c.lineTo(this.X(t), this.Y(y1)); c.stroke(); } for (const t of yt) { c.beginPath(); c.moveTo(this.X(x0), this.Y(t)); c.lineTo(this.X(x1), this.Y(t)); c.stroke(); } }
    c.strokeStyle = '#999';
    const ax = origin && y0 < 0 && y1 > 0 ? 0 : y0, ay = origin && x0 < 0 && x1 > 0 ? 0 : x0;
    c.beginPath(); c.moveTo(this.X(x0), this.Y(ax)); c.lineTo(this.X(x1), this.Y(ax)); c.stroke();
    c.beginPath(); c.moveTo(this.X(ay), this.Y(y0)); c.lineTo(this.X(ay), this.Y(y1)); c.stroke();
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (const t of xt) c.fillText(fmt(t, 3), this.X(t), this.Y(ax) + 4);
    c.textAlign = 'right'; c.textBaseline = 'middle';
    for (const t of yt) c.fillText(fmt(t, 3), this.X(ay) - 4, this.Y(t));
    c.fillStyle = C.black; c.font = '12px sans-serif';
    if (this.xlabel) { c.textAlign = 'right'; c.textBaseline = 'bottom'; c.fillText(this.xlabel, this.W - 4, this.H - 2); }
    if (this.ylabel) { c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText(this.ylabel, 4, 2); }
    c.restore(); return this;
  }
  // color every pixel block by f(x, y) -> css color (decision regions, densities). res = block size in px
  field(f, res = 4) {
    const c = this.ctx;
    for (let px = this.m; px < this.W - this.m; px += res) for (let py = this.m; py < this.H - this.m; py += res) {
      const col = f(this.invX(px + res / 2), this.invY(py + res / 2));
      if (col) { c.fillStyle = col; c.fillRect(px, py, res, res); }
    }
    return this;
  }
  // contour line f(x, y) = level (marching squares on an n x n grid)
  contour(f, level = 0, { color = C.black, width = 2, dash = null, n = 120 } = {}) {
    const [x0, x1] = this.xlim, [y0, y1] = this.ylim, dx = (x1 - x0) / n, dy = (y1 - y0) / n;
    const v = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: n + 1 }, (_, j) => f(x0 + i * dx, y0 + j * dy) - level));
    const c = this.ctx; c.save(); c.strokeStyle = color; c.lineWidth = width; if (dash) c.setLineDash(dash); c.beginPath();
    const lerp = (a, b) => a / (a - b);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const a = v[i][j], b = v[i + 1][j], cc = v[i + 1][j + 1], d = v[i][j + 1];
      const pts = [];
      if ((a > 0) !== (b > 0)) pts.push([x0 + (i + lerp(a, b)) * dx, y0 + j * dy]);
      if ((b > 0) !== (cc > 0)) pts.push([x0 + (i + 1) * dx, y0 + (j + lerp(b, cc)) * dy]);
      if ((d > 0) !== (cc > 0)) pts.push([x0 + (i + lerp(d, cc)) * dx, y0 + (j + 1) * dy]);
      if ((a > 0) !== (d > 0)) pts.push([x0 + i * dx, y0 + (j + lerp(a, d)) * dy]);
      for (let k = 0; k + 1 < pts.length; k += 2) { c.moveTo(this.X(pts[k][0]), this.Y(pts[k][1])); c.lineTo(this.X(pts[k + 1][0]), this.Y(pts[k + 1][1])); }
    }
    c.stroke(); c.restore(); return this;
  }
  // polyline through [[x,y],...]
  line(pts, { color = C.black, width = 2, dash = null, fill = null } = {}) {
    if (!pts.length) return this;
    const c = this.ctx; c.save(); c.strokeStyle = color; c.lineWidth = width; if (dash) c.setLineDash(dash);
    c.beginPath(); c.moveTo(this.X(pts[0][0]), this.Y(pts[0][1]));
    for (const p of pts.slice(1)) c.lineTo(this.X(p[0]), this.Y(p[1]));
    if (fill) { c.fillStyle = fill; c.closePath(); c.fill(); }
    if (width > 0) c.stroke();
    c.restore(); return this;
  }
  // graph of y = f(x) over the x range
  fn(f, opts = {}, n = 300) { const [a, b] = opts.domain || this.xlim; return this.line(linspace(a, b, n).map((x) => [x, f(x)]).filter((p) => isFinite(p[1])), opts); }
  // infinite line {x : w^T x + b = 0}, clipped to the view
  hyperplane(w, b, opts = {}) {
    const [x0, x1] = this.xlim, [y0, y1] = this.ylim;
    if (Math.abs(w[1]) > Math.abs(w[0])) return this.line([[x0, -(b + w[0] * x0) / w[1]], [x1, -(b + w[0] * x1) / w[1]]], opts);
    if (Math.abs(w[0]) < 1e-12) return this;
    return this.line([[-(b + w[1] * y0) / w[0], y0], [-(b + w[1] * y1) / w[0], y1]], opts);
  }
  // marker: shape 'o' (dot), 's' (square), 'x', '+'; ring: extra circle (e.g. misclassified)
  point(x, y, { color = C.base, shape = 'o', r = 5, ring = null, label = null } = {}) {
    const c = this.ctx, X = this.X(x), Y = this.Y(y);
    c.save(); c.fillStyle = color; c.strokeStyle = color; c.lineWidth = 2;
    if (shape === 's') c.fillRect(X - r, Y - r, 2 * r, 2 * r);
    else if (shape === 'x') { c.beginPath(); c.moveTo(X - r, Y - r); c.lineTo(X + r, Y + r); c.moveTo(X - r, Y + r); c.lineTo(X + r, Y - r); c.stroke(); }
    else if (shape === '+') { c.beginPath(); c.moveTo(X - r, Y); c.lineTo(X + r, Y); c.moveTo(X, Y - r); c.lineTo(X, Y + r); c.stroke(); }
    else if (shape === 'ring') { c.beginPath(); c.arc(X, Y, r, 0, 2 * Math.PI); c.stroke(); }
    else { c.beginPath(); c.arc(X, Y, r, 0, 2 * Math.PI); c.fill(); }
    if (ring) { c.strokeStyle = ring; c.beginPath(); c.arc(X, Y, r + 4, 0, 2 * Math.PI); c.stroke(); }
    if (label) { c.fillStyle = C.black; c.font = '12px sans-serif'; c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText(label, X + r + 2, Y - r); }
    c.restore(); return this;
  }
  arrow(from, to, { color = C.blue, width = 2.5, head = 9, label = null } = {}) {
    const c = this.ctx, X0 = this.X(from[0]), Y0 = this.Y(from[1]), X1 = this.X(to[0]), Y1 = this.Y(to[1]);
    const ang = Math.atan2(Y1 - Y0, X1 - X0);
    c.save(); c.strokeStyle = color; c.fillStyle = color; c.lineWidth = width;
    c.beginPath(); c.moveTo(X0, Y0); c.lineTo(X1 - head * 0.6 * Math.cos(ang), Y1 - head * 0.6 * Math.sin(ang)); c.stroke();
    c.beginPath(); c.moveTo(X1, Y1); c.lineTo(X1 - head * Math.cos(ang - 0.4), Y1 - head * Math.sin(ang - 0.4)); c.lineTo(X1 - head * Math.cos(ang + 0.4), Y1 - head * Math.sin(ang + 0.4)); c.closePath(); c.fill();
    if (label) { c.font = '12px sans-serif'; c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText(label, X1 + 4, Y1 - 2); }
    c.restore(); return this;
  }
  text(x, y, s, { color = C.black, size = 12, align = 'left', baseline = 'middle' } = {}) {
    const c = this.ctx; c.save(); c.fillStyle = color; c.font = `${size}px sans-serif`; c.textAlign = align; c.textBaseline = baseline; c.fillText(s, this.X(x), this.Y(y)); c.restore(); return this;
  }
  // a short label on a white box at (x, y), e.g. a value next to the object it belongs to
  tag(x, y, s, { color = C.black, size = 11, align = 'left', baseline = 'middle', bg = 'rgba(255,255,255,0.85)', border = null } = {}) {
    const c = this.ctx; c.save(); c.font = `${size}px sans-serif`;
    const w = c.measureText(s).width + 6, hh = size + 4, X = this.X(x), Y = this.Y(y);
    const x0 = align === 'center' ? X - w / 2 : align === 'right' ? X - w : X;
    const y0 = baseline === 'top' ? Y : baseline === 'bottom' ? Y - hh : Y - hh / 2;
    c.fillStyle = bg; c.fillRect(x0, y0, w, hh);
    if (border) { c.strokeStyle = border; c.lineWidth = 1; c.strokeRect(x0 + .5, y0 + .5, w - 1, hh - 1); }
    c.fillStyle = color; c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillText(s, x0 + 3, y0 + hh / 2);
    c.restore(); return this;
  }
  // ellipse {x : (x-mu)^T S^-1 (x-mu) = k^2} for a 2x2 covariance S
  ellipse(mu, S, k = 1, opts = {}) {
    const { values, vectors } = la.eigSym(S), pts = [];
    for (const t of linspace(0, 2 * Math.PI, 90)) {
      const a = k * Math.sqrt(Math.max(values[0], 0)) * Math.cos(t), b = k * Math.sqrt(Math.max(values[1], 0)) * Math.sin(t);
      pts.push([mu[0] + a * vectors[0][0] + b * vectors[1][0], mu[1] + a * vectors[0][1] + b * vectors[1][1]]);
    }
    return this.line(pts, opts);
  }
  // pointer interaction: register draggable points {get:()=>[x,y], set:(x,y)=>{}}; onClick(x, y, event) on empty area
  draggable(get, set) { this.draggables.push({ get, set }); return this; }
  onDrag(f) { this._onDrag = f; return this; }
  onClick(f) { this._onClick = f; return this; }
  _installPointer() {
    const pos = (e) => { const r = this.canvas.getBoundingClientRect(); const sx = this.W / r.width; return [(e.clientX - r.left) * sx, (e.clientY - r.top) * sx]; };
    this.canvas.addEventListener('pointerdown', (e) => {
      const [px, py] = pos(e);
      let best = null, bd = 12;
      for (const d of this.draggables) { const [x, y] = d.get(); const dist = Math.hypot(this.X(x) - px, this.Y(y) - py); if (dist < bd) { bd = dist; best = d; } }
      if (best) { this._drag = best; this.canvas.setPointerCapture(e.pointerId); e.preventDefault(); }
      else if (this._onClick) this._onClick(this.invX(px), this.invY(py), e);
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!this._drag) return;
      const [px, py] = pos(e);
      this._drag.set(clamp(this.invX(px), this.xlim[0], this.xlim[1]), clamp(this.invY(py), this.ylim[0], this.ylim[1]));
      if (this._onDrag) this._onDrag();
    });
    const end = () => { this._drag = null; };
    this.canvas.addEventListener('pointerup', end);
    this.canvas.addEventListener('pointercancel', end);
  }
}

// legend line under a plot: items [[color, label, shape]]
export function legend(parent, items) {
  const el = h('div', { class: 'pr-legend' });
  for (const [color, label, shape = 'o'] of items) {
    const sw = h('span', { class: 'pr-swatch' + (shape === 's' ? ' sq' : shape === '-' ? ' ln' : '') });
    sw.style.background = color;
    el.append(h('span', { class: 'pr-legend-item' }, sw, label));
  }
  parent.append(el);
  return el;
}

// ---------------------------------------------------------------- live charts for the result of a demo
// bars(parent, {width, height, ylabel, ymax, format}) -> {update(items), plot}
//   items: [{label, value, color}] or stacked [{label, parts: [[value, color], ...]}]; optional sub (2nd label line),
//   highlight (bold value). The axis grows with the largest value unless ymax is given.
export function bars(parent, { width = 300, height = 170, ylabel = '', ymax = null, format = (v) => fmt(v, 3) } = {}) {
  const plot = new Plot(parent, { width, height, xlim: [0, 1], ylim: [0, 1], ylabel, margin: 34 });
  function update(items) {
    const tot = items.map((it) => (it.parts ? it.parts.reduce((a, [v]) => a + v, 0) : it.value));
    const mx = Math.max(0, ...tot), mn = Math.min(0, ...tot);
    const hi = ymax ?? (mx > 0 ? mx * 1.25 : mn < 0 ? 0 : 1), lo = mn * 1.25;   // negative values grow downward; all zero: 0..1
    plot.setLimits([0, items.length], [lo, hi]);
    plot.clear().axes({ xticks: [] });
    if (lo < 0) plot.line([[0, 0], [items.length, 0]], { color: C.gray, width: 1 });
    const px = (hi - lo) / (plot.H - 2 * plot.m);   // data units per pixel
    items.forEach((it, i) => {
      let y = 0;
      for (const [v, col] of it.parts || [[it.value, it.color || C.base]]) {
        const v1 = v >= 0 ? Math.min(v, hi - y) : Math.max(v, lo - y);
        plot.line([[i + 0.18, y], [i + 0.18, y + v1], [i + 0.82, y + v1], [i + 0.82, y]], { color: col, width: 1, fill: alpha(col, 0.75) });
        y += v1;
      }
      const neg = tot[i] < 0;
      plot.text(i + 0.5, neg ? y - 3 * px : Math.min(y, hi - 14 * px) + 3 * px, format(tot[i]),
        { align: 'center', baseline: neg ? 'top' : 'bottom', size: it.highlight ? 13 : 12, color: it.highlight ? C.darkgreen : C.black });
      plot.text(i + 0.5, lo - 3 * px, it.label, { align: 'center', baseline: 'top', size: 10, color: C.gray });
      if (it.sub) plot.text(i + 0.5, lo - 15 * px, it.sub, { align: 'center', baseline: 'top', size: 9, color: C.gray });
    });
  }
  return { update, plot };
}

// trace(parent, {width, height, xlabel, ylabel, log}) -> {update(series, opts), plot}
//   series: [{values: [y0, y1, ...] or points [[x, y], ...], color, label}]; opts {mark: x (vertical marker),
//   xlim, ylim}. For values over iterations, steps, a parameter, ... (log: logarithmic y axis, values must be > 0)
export function trace(parent, { width = 300, height = 170, xlabel = '', ylabel = '', log = false } = {}) {
  const plot = new Plot(parent, { width, height, xlim: [0, 1], ylim: [0, 1], xlabel, ylabel, margin: 34 });
  function update(series, { mark = null, xlim = null, ylim = null } = {}) {
    const pts = series.map((s) => (s.values ? s.values.map((v, i) => [i, v]) : s.points).filter((p) => isFinite(p[1]) && (!log || p[1] > 0)));
    const all = pts.flat();
    const tr = (v) => (log ? Math.log10(v) : v);
    let x0 = Math.min(0, ...all.map((p) => p[0])), x1 = Math.max(1, ...all.map((p) => p[0]));
    let y0 = Math.min(...all.map((p) => tr(p[1]))), y1 = Math.max(...all.map((p) => tr(p[1])));
    if (!all.length) { y0 = 0; y1 = 1; }
    if (!log) y0 = Math.min(0, y0);
    if (y1 - y0 < 1e-9) { y1 += 0.5; y0 -= 0.5; }
    const pad = (y1 - y0) * 0.12;
    plot.setLimits(xlim || [x0, x1], ylim || [y0 - (log ? pad : 0), y1 + pad]);
    plot.clear().axes();
    if (log) plot.text(plot.xlim[0], plot.ylim[1], ' (log₁₀)', { size: 9, color: C.gray, baseline: 'top' });
    series.forEach((s, k) => {
      const p = pts[k].map(([x, y]) => [x, tr(y)]);
      plot.line(p, { color: s.color || C.base, width: 2.2, dash: s.dash || null });
      if (p.length) plot.point(p[p.length - 1][0], p[p.length - 1][1], { color: s.color || C.base, r: 3.5 });
      if (s.label && p.length) plot.tag(p[p.length - 1][0], p[p.length - 1][1], s.label, { color: s.color || C.base, size: 10, align: 'right', baseline: 'bottom' });
    });
    if (mark !== null) plot.line([[mark, plot.ylim[0]], [mark, plot.ylim[1]]], { color: C.black, width: 1, dash: [3, 3] });
  }
  return { update, plot };
}

// a column of plots beside the main plot: col = column(ui.stage); new Plot(col, ...) or bars(col, ...)
export function column(parent, gap = '.6rem') {
  const col = h('div', { class: 'pr-col' });
  col.style.display = 'flex'; col.style.flexDirection = 'column'; col.style.gap = gap;
  parent.append(col);
  return col;
}
