// Types of classifiers (slide "Types of Classifiers"): the k-nearest-neighbour classifier as an example of a
// nonparametric classifier -- on the slide's ten samples and on the Iris data.
const IRIS = '513514022 493014022 473213022 463115022 503614022 543917042 463414032 503415022 442914022 493115012 543715022 483416022 483014012 433011012 584012022 574415042 543913042 513514032 573817032 513815032 543417022 513715042 463610022 513317052 483419022 503016022 503416042 523515022 523414022 473216022 483116022 543415042 524115012 554214022 493115022 503212022 553513022 493614012 443013022 513415022 503513032 452313032 443213022 503516062 513819042 483014032 513816022 463214022 533715022 503314022 703247140 643245150 693149150 552340130 652846150 572845130 633347160 492433100 662946130 522739140 502035100 593042150 602240100 612947140 562936130 673144140 563045150 582741100 622245150 562539110 593248180 612840130 632549150 612847120 642943130 663044140 682848140 673050170 602945150 572635100 552438110 552437100 582739120 602751160 543045150 603445160 673147150 632344130 563041130 552540130 552644120 613046140 582640120 502333100 562742130 573042120 572942130 622943130 512530110 572841130 633360251 582751191 713059211 632956181 653058221 763066211 492545171 732963181 672558181 723661251 653251201 642753191 683055211 572550201 582851241 643253231 653055181 773867221 772669231 602250151 693257231 562849201 772867201 632749181 673357211 723260181 622848181 613049181 642856211 723058161 742861191 793864201 642856221 632851151 612656141 773061231 633456241 643155181 603048181 693154211 673156241 693151231 582751191 683259231 673357251 673052231 632550191 653052201 623454231 593051181'
  .split(' ').map((t) => [0, 2, 4, 6].map((i) => +t.slice(i, i + 2) / 10).concat(+t[8]));   // [sl, sw, pl, pw, class]

export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, select, button, fmt, alpha, column, bars } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const ui = layout(el, {
    title: 'k nearest neighbours: a nonparametric classifier',
    caption: 'The classifier keeps all training samples. A query point x (black cross, drag it) gets the majority class of ' +
      'its k nearest samples (connected by lines; the circle passes through the k-th neighbour). Background: the decision ' +
      'for every point of the plane. Click into the plot to add a sample of the selected class. Right: the votes of the k ' +
      'nearest samples for x; the winning class decides (ties: the class of the closest tied sample).',
  });
  const plot = new Plot(ui.stage, { width: 450, height: 380, xlim: [-2, 2], ylim: [-2, 2], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const vb = bars(column(ui.stage), { width: 280, height: 220, ylabel: 'votes for x', format: (v) => v.toFixed(0) });
  // the samples of the slide "Types of Classifiers" (class 0 blue, class 1 orange)
  const SLIDE = [[0.62, 0.3, 1], [-0.25, 0.62, 1], [1.5, 1.0, 1], [1.3, -1.1, 1], [0.9, 1.5, 1],
    [0.3, -0.3, 0], [-1.2, -0.5, 0], [-1.0, -1.2, 0], [-1.6, 0.6, 0], [-0.3, -1.4, 0]];
  const SETS = {
    slide: { X: () => SLIDE.map((p) => [...p]), lim: [[-2, 2], [-2, 2]], q: [0, 0], lab: ['x₁', 'x₂'] },
    sepal: { X: () => IRIS.filter((p) => p[4] < 2).map((p) => [p[0], p[1], p[4]]), lim: [[4.8, 8], [1.9, 3.9]], q: [6.2, 2.8], lab: ['sepal length (cm)', 'sepal width (cm)'] },
    petal: { X: () => IRIS.map((p) => [p[2], p[3], p[4]]), lim: [[0.8, 7.1], [0, 2.6]], q: [4.9, 1.6], lab: ['petal length (cm)', 'petal width (cm)'] },
  };
  let X = [], q = [0, 0];
  const ks = slider(ui.controls, 'k', { min: 1, max: 15, step: 2, value: 1, format: (v) => v.toFixed(0) }, draw);
  const ds = sel(ui.controls, 'data', [['slide', 'slide example'], ['sepal', 'Iris: sepal, 2 species'], ['petal', 'Iris: petal, 3 species']], 'slide', load);
  const cls = sel(ui.controls, 'add class', [['0', 'blue (versicolor)'], ['1', 'orange (virginica)'], ['2', 'green (setosa)']], '0');
  button(ui.controls, 'Reset data', load);
  plot.draggable(() => q, (u, v) => { q = [u, v]; draw(); });
  plot.onClick((u, v) => { X.push([u, v, +cls.get()]); draw(); });
  function load() {
    const s = SETS[ds.get()];
    X = s.X(); q = [...s.q];
    plot.setLimits(s.lim[0], s.lim[1], true); plot.xlabel = s.lab[0]; plot.ylabel = s.lab[1];
    draw();
  }
  function neighbours(x, k) { return X.map((p) => [Math.hypot(p[0] - x[0], p[1] - x[1]), p]).sort((a, b) => a[0] - b[0]).slice(0, Math.min(k, X.length)); }
  function vote(nn) {
    const v = [0, 0, 0]; for (const [, p] of nn) v[p[2]]++;
    const best = Math.max(...v);
    return { v, c: nn.find(([, p]) => v[p[2]] === best)[1][2] };   // tie: the class of the closest tied sample
  }
  // draw only inside the axes box
  const clipped = (f) => { const c = plot.ctx; c.save(); c.beginPath(); c.rect(plot.m, plot.m, plot.W - 2 * plot.m, plot.H - 2 * plot.m); c.clip(); f(); c.restore(); };
  function draw() {
    const k = ks.get() | 1;   // odd k
    plot.clear();
    if (X.length) plot.field((u, v) => alpha(CLASS[vote(neighbours([u, v], k)).c], 0.18), X.length > 60 ? 7 : 5);
    plot.axes();
    const nn = X.length ? neighbours(q, k) : [];
    for (const [, p] of nn) plot.line([q, [p[0], p[1]]], { color: C.gray, width: 1 });
    if (nn.length) { const rad = nn[nn.length - 1][0]; clipped(() => plot.ellipse(q, [[rad * rad, 0], [0, rad * rad]], 1, { color: C.black, width: 1.5, dash: [5, 4] })); }
    for (const p of X) plot.point(p[0], p[1], { color: CLASS[p[2]], shape: p[2] === 1 ? 's' : 'o', r: 4.5 });
    plot.point(q[0], q[1], { color: C.black, shape: 'x', r: 7, label: 'x' });
    if (!nn.length) { vb.plot.clear(); ui.readout.textContent = 'no training samples'; return; }
    const { v, c } = vote(nn), names = ['blue', 'orange', 'green'], K = ds.get() === 'petal' || X.some((p) => p[2] === 2) ? 3 : 2;
    vb.update(v.slice(0, K).map((n, i) => ({ label: names[i], value: n, color: CLASS[i], highlight: i === c, sub: i === c ? 'decides' : '' })));
    ui.readout.textContent = '';
  }
  load();
}
