// Haar-like rectangle features and the integral image (slides "Face Detection (cont.)" -- features, integral image
// II(x, y) = Σ_{x' ≤ x, y' ≤ y} I(x', y'), sum within D = 4 + 1 − (2 + 3)): any rectangle sum costs four look-ups,
// whatever its size; a two-rectangle feature needs 6, a three-rectangle 8, a four-rectangle 9.
export function mount(el, PR) {
  const { C, Plot, layout, select, bars } = PR;
  const ui = layout(el, {
    title: 'Rectangle features on a 24 × 24 window',
    caption: 'Left: a synthetic face (intensities 0-255) and the feature: value = Σ gray − Σ white. Drag the two red corners. ' +
      'Right: the integral image (dark = small, bright = large); 1-4 are the four look-ups for the whole rectangle D. ' +
      'Bottom: the cost -- look-ups in the integral image vs. pixels to add for the direct sum over D.',
  });
  const N = 24;
  const I = Array.from({ length: N }, (_, r) => Array.from({ length: N }, (_, c) => {
    const x = c + 0.5, y = r + 0.5, ell = (cx, cy, ax, ay) => ((x - cx) / ax) ** 2 + ((y - cy) / ay) ** 2 <= 1;
    let v = 60;
    if (ell(12, 12.5, 9, 11.5)) v = 185;                                     // face
    if (ell(12, 6.5, 8, 2)) v = 150;                                         // brows / forehead shadow
    if (ell(8, 9.5, 2.4, 1.4) || ell(16, 9.5, 2.4, 1.4)) v = 45;             // eyes
    if (x > 11 && x < 13 && y > 8 && y < 15) v = 215;                        // nose bridge
    if (ell(12, 18.5, 3.5, 1.1)) v = 70;                                     // mouth
    return v + ((r * 7 + c * 13) % 11) - 5;                                  // a little texture
  }));
  const II = Array.from({ length: N + 1 }, () => new Array(N + 1).fill(0));  // II[r][c] = Σ of rows < r, cols < c
  for (let r = 1; r <= N; r++) for (let c = 1; c <= N; c++) II[r][c] = I[r - 1][c - 1] + II[r - 1][c] + II[r][c - 1] - II[r - 1][c - 1];
  const opt = { width: 320, height: 320, xlim: [0, N], ylim: [0, N], equal: true, margin: 14 };
  const L = new Plot(ui.stage, opt), R = new Plot(ui.stage, opt);
  const cost = bars(ui.stage, { width: 340, height: 170, ylabel: 'operations' });
  const type = select(ui.controls, 'feature type', [['v2', 'two rectangles, top / bottom'], ['h2', 'two rectangles, left / right'],
    ['h3', 'three rectangles'], ['d4', 'four rectangles']], 'v2', draw); type.set('v2');
  let c0 = 4, r0 = 6, c1 = 20, r1 = 14;
  const clampI = (v) => Math.max(0, Math.min(N, Math.round(v)));
  L.draggable(() => [c0, N - r0], (x, y) => { c0 = Math.min(clampI(x), c1 - 2); r0 = Math.min(clampI(N - y), r1 - 2); draw(); });
  L.draggable(() => [c1, N - r1], (x, y) => { c1 = Math.max(clampI(x), c0 + 2); r1 = Math.max(clampI(N - y), r0 + 2); draw(); });
  const used = new Set();
  const look = (r, c) => { used.add(r + ',' + c); return II[r][c]; };
  const rsum = (ra, ca, rb, cb) => look(rb, cb) + look(ra, ca) - look(ra, cb) - look(rb, ca);   // 4 + 1 − (2 + 3)
  const rect = (P, ra, ca, rb, cb, fill, stroke) => P.line([[ca, N - ra], [cb, N - ra], [cb, N - rb], [ca, N - rb]], { color: stroke || C.black, width: stroke ? 1.5 : 0, fill });
  function parts() {          // [rows, cols, sign] of the sub-rectangles: +1 gray, -1 white
    const t = type.get(), cm = Math.round((c0 + c1) / 2), rm = Math.round((r0 + r1) / 2);
    const ct1 = Math.round(c0 + (c1 - c0) / 3), ct2 = Math.round(c0 + 2 * (c1 - c0) / 3);
    if (t === 'h2') return [[r0, c0, r1, cm, 1], [r0, cm, r1, c1, -1]];
    if (t === 'h3') return [[r0, c0, r1, ct1, -1], [r0, ct1, r1, ct2, 1], [r0, ct2, r1, c1, -1]];
    if (t === 'd4') return [[r0, c0, rm, cm, 1], [r0, cm, rm, c1, -1], [rm, c0, r1, cm, -1], [rm, cm, r1, c1, 1]];
    return [[r0, c0, rm, c1, -1], [rm, c0, r1, c1, 1]];
  }
  function draw() {
    L.clear(); R.clear();
    const maxII = II[N][N];
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const g = I[r][c], h = Math.round(255 * II[r + 1][c + 1] / maxII);
      rect(L, r, c, r + 1, c + 1, `rgb(${g},${g},${g})`, null);
      rect(R, r, c, r + 1, c + 1, `rgb(${h},${h},${Math.min(255, h + 20)})`, null);
    }
    used.clear();
    let value = 0;
    for (const [ra, ca, rb, cb, s] of parts()) {
      value += s * rsum(ra, ca, rb, cb);
      rect(L, ra, ca, rb, cb, s > 0 ? 'rgba(120,120,120,0.55)' : 'rgba(255,255,255,0.55)', C.black);
    }
    const nLook = used.size;
    rect(L, r0, c0, r1, c1, null, C.red);
    L.point(c0, N - r0, { color: C.red, r: 5 }); L.point(c1, N - r1, { color: C.red, r: 5 });
    rect(R, r0, c0, r1, c1, null, C.red);
    [[r0, c0, '1'], [r0, c1, '2'], [r1, c0, '3'], [r1, c1, '4']].forEach(([r, c, s]) => R.point(c, N - r, { color: C.red, r: 4, label: s }));
    let direct = 0; for (let r = r0; r < r1; r++) for (let c = c0; c < c1; c++) direct += I[r][c];
    const [v1, v2, v3, v4] = [II[r0][c0], II[r0][c1], II[r1][c0], II[r1][c1]];
    L.tag(0.2, N - 0.2, `Σ gray − Σ white = ${value}`, { baseline: 'top', border: C.gray });
    R.tag(0.2, N - 0.2, `D = 4 + 1 − (2 + 3) = ${v4 + v1 - v2 - v3}`, { baseline: 'top', border: C.red });
    R.tag(N - 0.2, 0.2, `direct sum: ${direct}`, { align: 'right', baseline: 'bottom', size: 10 });
    cost.update([{ label: 'D via II', sub: 'look-ups', value: 4, color: C.green }, { label: 'feature via II', sub: 'look-ups', value: nLook, color: C.green },
      { label: 'D directly', sub: `${c1 - c0} × ${r1 - r0} pixels`, value: (c1 - c0) * (r1 - r0), color: C.red }]);
    ui.readout.textContent = `whole rectangle D: ${v4} + ${v1} − (${v2} + ${v3}) = ${v4 + v1 - v2 - v3}`;
  }
  draw();
}
