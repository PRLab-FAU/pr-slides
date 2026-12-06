// The Iris example (slides "Example (cont.)": sepal length, sepal width, the feature vector x^T = [x_1, x_2]):
// histogram of one feature with a threshold and costs, and the 2-D feature space with a linear classifier
// (Gaussian classifier with a shared covariance matrix, equal priors).
const IRIS = '513514022 493014022 473213022 463115022 503614022 543917042 463414032 503415022 442914022 493115012 543715022 483416022 483014012 433011012 584012022 574415042 543913042 513514032 573817032 513815032 543417022 513715042 463610022 513317052 483419022 503016022 503416042 523515022 523414022 473216022 483116022 543415042 524115012 554214022 493115022 503212022 553513022 493614012 443013022 513415022 503513032 452313032 443213022 503516062 513819042 483014032 513816022 463214022 533715022 503314022 703247140 643245150 693149150 552340130 652846150 572845130 633347160 492433100 662946130 522739140 502035100 593042150 602240100 612947140 562936130 673144140 563045150 582741100 622245150 562539110 593248180 612840130 632549150 612847120 642943130 663044140 682848140 673050170 602945150 572635100 552438110 552437100 582739120 602751160 543045150 603445160 673147150 632344130 563041130 552540130 552644120 613046140 582640120 502333100 562742130 573042120 572942130 622943130 512530110 572841130 633360251 582751191 713059211 632956181 653058221 763066211 492545171 732963181 672558181 723661251 653251201 642753191 683055211 572550201 582851241 643253231 653055181 773867221 772669231 602250151 693257231 562849201 772867201 632749181 673357211 723260181 622848181 613049181 642856211 723058161 742861191 793864201 642856221 632851151 612656141 773061231 633456241 643155181 603048181 693154211 673156241 693151231 582751191 683259231 673357251 673052231 632550191 653052201 623454231 593051181'
  .split(' ').map((t) => [0, 2, 4, 6].map((i) => +t.slice(i, i + 2) / 10).concat(+t[8]));   // [sl, sw, pl, pw, class]

export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, select, button, checkbox, la, fmt, alpha } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const NAMES = ['versicolor', 'virginica', 'setosa'], FEAT = ['sepal length', 'sepal width', 'petal length', 'petal width'];
  const ui = layout(el, {
    title: 'Iris flowers: one feature or two?',
    caption: 'Blue: Iris versicolor, orange: Iris virginica, green: Iris setosa (Fisher/Anderson 1936, 50 flowers each). ' +
      'Left: histogram of the feature x₁ with a threshold θ (left of θ: bucket of the first species, right: of the second). Right: the two chosen features ' +
      'as a feature vector; background and black line: a linear classifier trained on these flowers (tiny offsets make ' +
      'identical flowers visible).',
  });
  const hist = new Plot(ui.stage, { width: 330, height: 280, xlim: [4, 8], ylim: [0, 12], xlabel: 'cm', ylabel: 'count' });
  const scat = new Plot(ui.stage, { width: 360, height: 280, xlim: [4, 8], ylim: [2, 4], xlabel: 'x₁', ylabel: 'x₂' });
  const opts = FEAT.map((n, i) => [String(i), n]);
  const fx = sel(ui.controls, 'x₁', opts, '0', () => { fit(); draw(); });
  const fy = sel(ui.controls, 'x₂', opts, '1', () => { fit(); draw(); });
  const sp = sel(ui.controls, 'species', [['01', 'versicolor vs. virginica'], ['20', 'setosa vs. versicolor'], ['012', 'all three']], '01', () => { fit(); draw(); });
  const range = () => { const v = IRIS.map((p) => p[+fx.get()]); return [Math.min(...v) - 0.2, Math.max(...v) + 0.2]; };
  const th = slider(ui.controls, 'threshold θ', { min: 0, max: 1, step: 0.005, value: 0.5, format: (v) => { const [a, b] = range(); return fmt(a + v * (b - a)) + ' cm'; } }, draw);
  const cost = slider(ui.controls, 'cost of a mistake left of θ', { min: 1, max: 10, step: 1, value: 1, format: (v) => v.toFixed(0) + ' × (right of θ: 1)' }, draw);
  button(ui.controls, 'Best θ for these costs', () => { const [a, b] = range(); th.set((bestTheta() - a) / (b - a)); draw(); });
  const lin = checkbox(ui.controls, 'linear classifier', true, draw);
  let model = null;
  const classes = () => sp.get().split('').map(Number);
  const data = () => IRIS.filter((p) => classes().includes(p[4]));
  function fit() {   // shared covariance S_w, discriminants g_k(x) = mu_k^T S^-1 x - mu_k^T S^-1 mu_k / 2
    const D = data(), i = +fx.get(), j = +fy.get(), K = classes();
    const mus = K.map((k) => la.mean(D.filter((p) => p[4] === k).map((p) => [p[i], p[j]])));
    const S = [[0, 0], [0, 0]];
    K.forEach((k, n) => { const c = la.cov(D.filter((p) => p[4] === k).map((p) => [p[i], p[j]]), mus[n]); for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) S[a][b] += c[a][b] / K.length; });
    S[0][0] += 1e-6; S[1][1] += 1e-6;
    const Si = la.inv(S);
    model = K.map((k, n) => { const w = la.matvec(Si, mus[n]); return { k, w, b: -la.dot(w, mus[n]) / 2 }; });
  }
  const predict = (x) => model.reduce((best, m) => (la.dot(m.w, x) + m.b > la.dot(best.w, x) + best.b ? m : best)).k;
  function bucketErrors(t) {   // two classes: first class (blue bucket) left of t
    const [A, B] = classes(), D = data(), i = +fx.get();
    return [D.filter((p) => p[4] === A && p[i] > t).length, D.filter((p) => p[4] === B && p[i] <= t).length];
  }
  function bestTheta() {
    const [a, b] = range(); let best = a, bc = Infinity;
    for (let t = a; t <= b; t += 0.05) { const [e1, e2] = bucketErrors(t), c = e1 + cost.get() * e2; if (c < bc) { bc = c; best = t; } }
    return best;
  }
  function draw() {
    const i = +fx.get(), j = +fy.get(), K = classes(), D = data(), [a, b] = range(), t = a + th.get() * (b - a);
    // histogram, bins of 0.2 cm
    const bins = {}; let ymax = 1;
    for (const p of D) { const key = Math.floor(p[i] / 0.2 + 1e-9); bins[key] ||= {}; bins[key][p[4]] = (bins[key][p[4]] || 0) + 1; ymax = Math.max(ymax, bins[key][p[4]]); }
    hist.setLimits([a, b], [0, ymax + 2]); hist.xlabel = FEAT[i] + ' (cm)';
    hist.clear().axes();
    for (const [key, cnt] of Object.entries(bins)) for (const k of K) if (cnt[k]) {
      const x0 = key * 0.2;
      hist.line([[x0, 0], [x0, cnt[k]], [x0 + 0.2, cnt[k]], [x0 + 0.2, 0]], { color: CLASS[k], width: 1.5, fill: alpha(CLASS[k], 0.3) });
    }
    hist.line([[t, 0], [t, ymax + 2]], { color: C.black, width: 2 });
    // scatter
    const vy = IRIS.map((p) => p[j]);
    scat.setLimits([a, b], [Math.min(...vy) - 0.2, Math.max(...vy) + 0.2]); scat.xlabel = FEAT[i]; scat.ylabel = FEAT[j];
    scat.clear();
    if (lin.get()) scat.field((u, v) => alpha(CLASS[predict([u, v])], 0.15), 5);
    scat.axes();
    if (lin.get() && K.length === 2) scat.contour((u, v) => la.dot(model[0].w, [u, v]) + model[0].b - la.dot(model[1].w, [u, v]) - model[1].b, 0, { color: C.black, width: 2, n: 80 });
    D.forEach((p, n) => scat.point(p[i] + 0.025 * Math.sin(n * 7.3), p[j] + 0.025 * Math.cos(n * 3.1), { color: CLASS[p[4]], shape: p[4] === 1 ? 's' : 'o', r: 3.5 }));
    const lerr = D.filter((p) => predict([p[i], p[j]]) !== p[4]).length;
    let txt = `linear classifier on (${FEAT[i]}, ${FEAT[j]}): ${lerr} of ${D.length} flowers misclassified`;
    if (K.length === 2) {
      const [e1, e2] = bucketErrors(t);
      txt = `θ = ${fmt(t)} cm on ${FEAT[i]} alone: ${e1} ${NAMES[K[0]]} right of θ, ${e2} ${NAMES[K[1]]} left of θ ` +
        `(cost ${e1 + cost.get() * e2});  ` + txt;
    }
    ui.readout.textContent = txt;
  }
  fit(); th.set((bestTheta() - range()[0]) / (range()[1] - range()[0])); draw();
}
