// Dynamic time warping and the DTW kernel (slides "Kernels for Feature Sequences (cont.)" with the example
// x = (0,1,3,2,0,0), y = (0,0,1,2,3,3,2,0), cost |x_i − y_j|): cost matrix, optimal warping path, D and k = e^(−D).
export function mount(el, PR) {
  const { C, Plot, layout, select, button, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'Dynamic time warping of two scalar sequences',
    caption: 'Top: sequence x (blue, upper row) and y (orange, lower row); gray lines connect the matched frames of the optimal ' +
      'warping path. Drag the dots up and down to change the values. Bottom: the cost matrix |x_i − y_j| (rows i, columns j); ' +
      'shaded cells: the optimal path from the top left to the bottom right. Right: the cost accumulated along the path ' +
      '(each step adds |x_v(k) − y_w(k)|) and the resulting DTW kernel value.',
  });
  const S = new Plot(ui.stage, { width: 440, height: 230, xlim: [0, 11], ylim: [-0.6, 9.2] });
  const col = column(ui.stage);
  const acc = trace(col, { width: 300, height: 230, xlabel: 'path step k', ylabel: 'accumulated cost' });
  const M = new Plot(ui.stage, { width: 440, height: 300, xlim: [-1, 10], ylim: [-10, 1], margin: 10 });
  const PRESETS = {
    slide: [[0, 1, 3, 2, 0, 0], [0, 0, 1, 2, 3, 3, 2, 0]],
    stretch: [[0], [1, 1, 1]],
    shift: [[0, 0, 1, 3, 1, 0, 0], [0, 1, 3, 1, 0, 0, 0]],
  };
  let x = [...PRESETS.slide[0]], y = [...PRESETS.slide[1]];
  const BX = 5;   // baseline of x in the top plot
  for (let i = 0; i < 10; i++) {
    S.draggable(() => (i < x.length ? [i + 1.5, BX + x[i]] : [-99, -99]), (u, v) => { if (i < x.length) { x[i] = Math.max(0, Math.min(3.5, Math.round((v - BX) * 2) / 2)); draw(); } });
    S.draggable(() => (i < y.length ? [i + 1, y[i]] : [-99, -99]), (u, v) => { if (i < y.length) { y[i] = Math.max(0, Math.min(3.5, Math.round(v * 2) / 2)); draw(); } });
  }
  function dtw(a, b) {
    const p = a.length, q = b.length, A = Array.from({ length: p + 1 }, () => new Array(q + 1).fill(Infinity));
    A[0][0] = 0;
    for (let i = 1; i <= p; i++) for (let j = 1; j <= q; j++) A[i][j] = Math.abs(a[i - 1] - b[j - 1]) + Math.min(A[i - 1][j - 1], A[i - 1][j], A[i][j - 1]);
    const path = []; let i = p, j = q;
    while (i > 0 && j > 0) {
      path.unshift([i, j]);
      const d = A[i - 1][j - 1], u = A[i - 1][j], l = A[i][j - 1];
      if (i === 1 && j === 1) break;
      if (d <= u && d <= l) { i--; j--; } else if (u <= l) i--; else j--;
    }
    return { cost: A[p][q], path };
  }
  function draw() {
    const { cost, path } = dtw(x, y), p = x.length, q = y.length;
    S.clear();
    S.line([[1, BX], [10.5, BX]], { color: C.lightgray, width: 1 }); S.line([[0.5, 0], [10.5, 0]], { color: C.lightgray, width: 1 });
    for (const [i, j] of path) S.line([[i + 0.5, BX + x[i - 1]], [j, y[j - 1]]], { color: C.gray, width: 1 });
    S.line(x.map((v, i) => [i + 1.5, BX + v]), { color: C.base, width: 2 });
    S.line(y.map((v, j) => [j + 1, v]), { color: C.orange, width: 2 });
    x.forEach((v, i) => S.point(i + 1.5, BX + v, { color: C.base }));
    y.forEach((v, j) => S.point(j + 1, v, { color: C.orange }));
    S.text(0.2, BX + 0.5, 'x', { color: C.base, size: 14 }); S.text(0.2, 0.5, 'y', { color: C.orange, size: 14 });
    M.setLimits([-1.2, Math.max(q, 4) + 0.2], [-Math.max(p, 4) - 0.2, 1.2]);
    M.clear();
    const onPath = new Set(path.map(([i, j]) => `${i},${j}`));
    for (let i = 1; i <= p; i++) for (let j = 1; j <= q; j++) {
      const cell = [[j - 1, -i], [j, -i], [j, -i + 1], [j - 1, -i + 1]];
      M.line([...cell, cell[0]], { color: C.lightgray, width: 1, fill: onPath.has(`${i},${j}`) ? alpha(C.base, .3) : null });
      M.text(j - 0.5, -i + 0.5, fmt(Math.abs(x[i - 1] - y[j - 1])), { align: 'center', size: 12 });
    }
    x.forEach((v, i) => M.text(-0.5, -i - 0.5, fmt(v), { align: 'center', color: C.base, size: 12 }));
    y.forEach((v, j) => M.text(j + 0.5, 0.5, fmt(v), { align: 'center', color: C.orange, size: 12 }));
    const Dp = cost / p, cum = [0];
    for (const [i, j] of path) cum.push(cum[cum.length - 1] + Math.abs(x[i - 1] - y[j - 1]));
    acc.update([{ values: cum, color: C.base }], { ylim: [0, Math.max(2, cost * 1.6)] });
    acc.plot.tag(acc.plot.xlim[0], acc.plot.ylim[1], `${path.length} index pairs, cost = ${fmt(cost)}`, { baseline: 'top', size: 10 });
    acc.plot.tag(acc.plot.xlim[0], acc.plot.ylim[1] - (acc.plot.ylim[1] - acc.plot.ylim[0]) * 0.11, `D = cost/p = ${fmt(Dp)}, k = e^(−D) = ${fmt(Math.exp(-Dp))}`, { baseline: 'top', size: 10, color: C.darkgreen });
    ui.readout.textContent = '';
  }
  select(ui.controls, 'example', [['slide', 'slide example'], ['stretch', 'Geek Break: (0) vs. (1, 1, 1)'], ['shift', 'same shape, shifted in time']], 'slide',
    (v) => { x = [...PRESETS[v][0]]; y = [...PRESETS[v][1]]; draw(); });
  button(ui.controls, 'x: add frame', () => { if (x.length < 10) { x.push(x[x.length - 1] ?? 0); draw(); } });
  button(ui.controls, 'x: remove frame', () => { if (x.length > 1) { x.pop(); draw(); } });
  button(ui.controls, 'y: add frame', () => { if (y.length < 10) { y.push(y[y.length - 1] ?? 0); draw(); } });
  button(ui.controls, 'y: remove frame', () => { if (y.length > 1) { y.pop(); draw(); } });
  draw();
}
