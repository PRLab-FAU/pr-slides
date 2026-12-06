// Overfitting and generalization (slides "Example (cont.)" with the flexible boundary and with the simpler boundary):
// k-NN on the Iris data, training vs. test error as a function of k.
const IRIS = '513514022 493014022 473213022 463115022 503614022 543917042 463414032 503415022 442914022 493115012 543715022 483416022 483014012 433011012 584012022 574415042 543913042 513514032 573817032 513815032 543417022 513715042 463610022 513317052 483419022 503016022 503416042 523515022 523414022 473216022 483116022 543415042 524115012 554214022 493115022 503212022 553513022 493614012 443013022 513415022 503513032 452313032 443213022 503516062 513819042 483014032 513816022 463214022 533715022 503314022 703247140 643245150 693149150 552340130 652846150 572845130 633347160 492433100 662946130 522739140 502035100 593042150 602240100 612947140 562936130 673144140 563045150 582741100 622245150 562539110 593248180 612840130 632549150 612847120 642943130 663044140 682848140 673050170 602945150 572635100 552438110 552437100 582739120 602751160 543045150 603445160 673147150 632344130 563041130 552540130 552644120 613046140 582640120 502333100 562742130 573042120 572942130 622943130 512530110 572841130 633360251 582751191 713059211 632956181 653058221 763066211 492545171 732963181 672558181 723661251 653251201 642753191 683055211 572550201 582851241 643253231 653055181 773867221 772669231 602250151 693257231 562849201 772867201 632749181 673357211 723260181 622848181 613049181 642856211 723058161 742861191 793864201 642856221 632851151 612656141 773061231 633456241 643155181 603048181 693154211 673156241 693151231 582751191 683259231 673357251 673052231 632550191 653052201 623454231 593051181'
  .split(' ').map((t) => [0, 2, 4, 6].map((i) => +t.slice(i, i + 2) / 10).concat(+t[8]));   // [sl, sw, pl, pw, class]

export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, checkbox, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Training error vs. test error (k-NN on Iris)',
    caption: 'Iris versicolor (blue) vs. virginica (orange), features sepal length and sepal width. The 100 flowers are split ' +
      'at random into 50 training flowers (filled) and 50 test flowers (×). Left: decision regions of the k-nearest-neighbour ' +
      'classifier trained on the training flowers. Right: training error (blue) and test error (orange) for all k; small k = ' +
      'flexible boundary; green ring: the k with the lowest test error.',
  });
  const plot = new Plot(ui.stage, { width: 380, height: 300, xlim: [4.8, 8], ylim: [1.9, 3.9], equal: true, xlabel: 'sepal length (cm)', ylabel: 'sepal width (cm)' });
  const curve = new Plot(ui.stage, { width: 320, height: 300, xlim: [0, 32], ylim: [0, 0.7], xlabel: 'k  (← more flexible)', ylabel: 'error rate' });
  const ks = slider(ui.controls, 'k', { min: 1, max: 31, step: 2, value: 1, format: (v) => v.toFixed(0) }, draw);
  const showTest = checkbox(ui.controls, 'show test flowers', true, draw);
  button(ui.controls, 'New random split', () => { split(++seed); draw(); });
  const D = IRIS.filter((p) => p[4] < 2).map((p) => [p[0], p[1], p[4]]);
  let seed = 1, train = [], test = [], errs = [];
  function knn(T, x, k, skipSelf = -1) {
    const nn = T.map((p, i) => [i === skipSelf ? Infinity : Math.hypot(p[0] - x[0], p[1] - x[1]), p[2]]).sort((a, b) => a[0] - b[0]).slice(0, k);
    const v1 = nn.filter((n) => n[1] === 1).length;
    return v1 * 2 > nn.length ? 1 : 0;              // k odd: no ties
  }
  function split(s) {
    const r = rng(s), idx = r.shuffle(D.map((_, i) => i));
    // stratified: 25 training flowers per class
    const per = [[], []]; for (const i of idx) per[D[i][2]].push(i);
    train = [...per[0].slice(0, 25), ...per[1].slice(0, 25)].map((i) => D[i]);
    test = [...per[0].slice(25), ...per[1].slice(25)].map((i) => D[i]);
    errs = [];
    for (let k = 1; k <= 31; k += 2) {
      const tr = train.filter((p) => knn(train, p, k) !== p[2]).length / train.length;
      const te = test.filter((p) => knn(train, p, k) !== p[2]).length / test.length;
      errs.push([k, tr, te]);
    }
  }
  function draw() {
    const k = ks.get() | 1;   // odd k
    plot.clear();
    plot.field((u, v) => alpha(CLASS[knn(train, [u, v], k)], 0.18), 5);
    plot.axes();
    const jit = (n) => [0.02 * Math.sin(n * 7.3), 0.02 * Math.cos(n * 3.1)];
    train.forEach((p, n) => { const [a, b] = jit(n); plot.point(p[0] + a, p[1] + b, { color: CLASS[p[2]], shape: p[2] ? 's' : 'o', r: 4 }); });
    if (showTest.get()) test.forEach((p, n) => { const [a, b] = jit(n + 99); plot.point(p[0] + a, p[1] + b, { color: CLASS[p[2]], shape: 'x', r: 4 }); });
    curve.clear().axes({ xticks: [1, 5, 9, 13, 17, 21, 25, 29], yticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] });
    curve.line(errs.map((e) => [e[0], e[1]]), { color: C.base, width: 2.5 });
    curve.line(errs.map((e) => [e[0], e[2]]), { color: C.orange, width: 2.5 });
    curve.text(31, 0.66, 'test', { color: C.orange, align: 'right' }); curve.text(31, 0.61, 'training', { color: C.base, align: 'right' });
    curve.line([[k, 0], [k, 0.7]], { color: C.black, width: 1, dash: [4, 4] });
    const e = errs[(k - 1) / 2], best = errs.reduce((a, b) => (b[2] < a[2] ? b : a));
    curve.point(k, e[1], { color: C.base, r: 4 }); curve.point(k, e[2], { color: C.orange, r: 4 });
    curve.point(best[0], best[2], { color: C.green, shape: 'ring', r: 7 });
    curve.tag(0, 0.7, `k = ${k}: training ${fmt(100 * e[1], 3)} %, test ${fmt(100 * e[2], 3)} %`, { baseline: 'top', size: 11 });
    curve.tag(best[0], best[2] - 0.02, `best k = ${best[0]}: ${fmt(100 * best[2], 3)} %`, { color: C.darkgreen, align: 'center', baseline: 'top', size: 10 });
    ui.readout.textContent = '';
  }
  split(seed); draw();
}
