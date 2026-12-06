// Data leakage in cross-validation (Geek Break "Leakage (1/2)", "Leakage (2/2)"): pure noise, m = 60 samples (30/30
// random labels), d random features. Select the 20 features with the largest class-mean difference -- on all data
// (wrong) or inside each training fold (right) -- then 5-fold CV with a nearest-class-mean classifier.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, alpha, column, bars } = PR;
  const ui = layout(el, {
    title: 'Cross-validation on pure noise: where does the feature selection happen?',
    caption: 'Histogram of the 5-fold CV accuracy over noise data sets. Red: feature selection on all 60 samples before ' +
      'the CV loop. Green: selection repeated inside every training fold. The true accuracy is 50 % (dashed line). ' +
      'Right: the mean CV accuracy of both procedures -- only the green one is honest.',
  });
  const P = new Plot(ui.stage, { width: 460, height: 260, xlim: [0.2, 1.02], ylim: [0, 20], xlabel: 'CV accuracy', ylabel: '# data sets' });
  const col = column(ui.stage);
  const cmp = bars(col, { width: 300, height: 220, ylabel: 'mean CV accuracy (%)', ymax: 100, format: (v) => fmt(v, 3) + ' %' });
  const ds = slider(ui.controls, 'features d', { min: 100, max: 10000, step: 100, value: 10000, format: (v) => v.toFixed(0) }, () => {});
  let seed = 0, res = [];
  button(ui.controls, 'Run 20 noise data sets', run);
  const m = 60, q = 20, K = 5;
  function topFeatures(X, y, d, rows) {      // indices of the q features with the largest |class-mean difference| on rows
    const diff = new Float64Array(d), np = rows.filter((i) => y[i] > 0).length, nn = rows.length - np;
    for (const i of rows) { const w = y[i] > 0 ? 1 / np : -1 / nn, off = i * d; for (let j = 0; j < d; j++) diff[j] += w * X[off + j]; }
    return [...Array(d).keys()].sort((a, b) => Math.abs(diff[b]) - Math.abs(diff[a])).slice(0, q);
  }
  function ncmAcc(X, y, d, feats, train, test) {   // nearest class mean on the selected features
    const mu = { 1: new Float64Array(q), '-1': new Float64Array(q) }, n = { 1: 0, '-1': 0 };
    for (const i of train) { n[y[i]]++; feats.forEach((f, k) => { mu[y[i]][k] += X[i * d + f]; }); }
    for (const c of [1, -1]) for (let k = 0; k < q; k++) mu[c][k] /= n[c];
    let ok = 0;
    for (const i of test) {
      let dp = 0, dn = 0; feats.forEach((f, k) => { const v = X[i * d + f]; dp += (v - mu[1][k]) ** 2; dn += (v - mu[-1][k]) ** 2; });
      if ((dp < dn ? 1 : -1) === y[i]) ok++;
    }
    return ok;
  }
  function one(r, d) {
    const X = new Float64Array(m * d); for (let i = 0; i < m * d; i++) X[i] = r.normal();
    const y = r.shuffle(Array.from({ length: m }, (_, i) => (i < m / 2 ? 1 : -1)));
    const idx = [...Array(m).keys()], folds = Array.from({ length: K }, (_, f) => idx.filter((i) => i % K === f));
    const leak = topFeatures(X, y, d, idx);
    let wrong = 0, right = 0;
    for (const test of folds) {
      const train = idx.filter((i) => !test.includes(i));
      wrong += ncmAcc(X, y, d, leak, train, test);
      right += ncmAcc(X, y, d, topFeatures(X, y, d, train), train, test);
    }
    return [wrong / m, right / m];
  }
  function run() {
    const r = rng(100 + seed++), d = ds.get();
    res = Array.from({ length: 20 }, () => one(r, d)); res.d = d;
    draw();
  }
  function draw() {
    P.clear().axes({ xticks: [0.3, 0.5, 0.7, 0.9, 1] });
    const h = 0.05;
    [[0, C.red], [1, C.green]].forEach(([c, col]) => {
      const cnt = {}; res.forEach((v) => { const b = Math.min(19, Math.floor(v[c] / h + 1e-9)); cnt[b] = (cnt[b] || 0) + 1; });
      for (const [b, n] of Object.entries(cnt)) P.line([[b * h, 0], [b * h, n], [(+b + 1) * h, n], [(+b + 1) * h, 0]], { color: col, width: 1.5, fill: alpha(col, .35) });
    });
    P.line([[0.5, 0], [0.5, 20]], { color: C.black, width: 1.5, dash: [5, 4] });
    const mean = (c) => res.reduce((s, v) => s + v[c], 0) / res.length;
    [[0, C.red], [1, C.green]].forEach(([c, col]) => P.line([[mean(c), 0], [mean(c), 20]], { color: col, width: 2 }));
    cmp.update([{ label: 'selection outside', sub: 'the CV loop', value: 100 * mean(0), color: C.red },
      { label: 'selection inside', sub: 'every fold', value: 100 * mean(1), color: C.green, highlight: true }, { label: 'true', value: 50, color: C.gray }]);
    ui.readout.textContent = `d = ${res.d} features, 20 noise data sets`;
  }
  run();
}
