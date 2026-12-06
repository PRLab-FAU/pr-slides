// AUC as a probability (Geek Break "AUC as a probability (1/3) Count the ranked pairs", "(2/3) The ROC staircase"):
// the area under the empirical ROC curve equals the fraction of (positive, negative) pairs with s_+ > s_-.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'AUC = fraction of correctly ranked pairs',
    caption: 'Left: scores of the positives (blue dots, top row) and negatives (orange squares, bottom row) -- drag them ' +
      'sideways. Green lines: pairs ranked correctly (s₊ > s₋), red dashed: wrong order. Right: the ROC staircase; ' +
      'every cell is one (positive, negative) pair, green cells lie under the curve. The dashed line θ is the threshold of ' +
      'the black point on the ROC curve.',
  });
  const top = new Plot(ui.stage, { width: 380, height: 220, xlim: [0, 1], ylim: [-0.6, 1.6], xlabel: 'score s', ylabel: '' });
  const roc = new Plot(ui.stage, { width: 300, height: 300, xlim: [0, 1], ylim: [0, 1], equal: true, xlabel: 'FPR', ylabel: 'TPR' });
  const SLIDE = { pos: [0.9, 0.7, 0.4], neg: [0.8, 0.3, 0.2] };
  let P = [], N = [];
  const r = rng(9);
  const th = slider(ui.controls, 'threshold θ', { min: 0, max: 1, step: 0.01, value: 0.5 }, draw);
  button(ui.controls, 'Slide example', () => { load(); draw(); });
  button(ui.controls, 'Add positive', () => { P.push({ s: Math.round(r.uniform(0.3, 0.98) * 100) / 100 }); redrag(); draw(); });
  button(ui.controls, 'Add negative', () => { N.push({ s: Math.round(r.uniform(0.02, 0.7) * 100) / 100 }); redrag(); draw(); });
  function load() { P = SLIDE.pos.map((s) => ({ s })); N = SLIDE.neg.map((s) => ({ s })); redrag(); }
  function redrag() {
    top.draggables = [];
    P.forEach((p) => top.draggable(() => [p.s, 1], (u) => { p.s = Math.round(u * 100) / 100; draw(); }));
    N.forEach((n) => top.draggable(() => [n.s, 0], (u) => { n.s = Math.round(u * 100) / 100; draw(); }));
  }
  function draw() {
    const np = P.length, nn = N.length, t = th.get();
    top.clear().axes({ grid: false, yticks: [] });
    let good = 0;
    for (const p of P) for (const n of N) {
      const ok = p.s > n.s, tie = p.s === n.s;
      good += ok ? 1 : tie ? 0.5 : 0;
      top.line([[p.s, 1], [n.s, 0]], ok ? { color: C.darkgreen, width: 1.5 } : { color: tie ? C.gray : C.red, width: 1.5, dash: [5, 4] });
    }
    top.line([[t, -0.3], [t, 1.4]], { color: C.black, width: 1.5, dash: [3, 3] });
    for (const p of P) top.point(p.s, 1, { color: C.base, r: 6, label: fmt(p.s) });
    for (const n of N) top.point(n.s, 0, { color: C.orange, shape: 's', r: 6, label: fmt(n.s) });
    top.text(0.01, 1.45, 'positives', { color: C.base, size: 11 }); top.text(0.01, -0.45, 'negatives', { color: C.orange, size: 11 });
    // staircase: lower θ past the scores from high to low
    const ps = P.map((p) => p.s).sort((a, b) => b - a), ns = N.map((n) => n.s).sort((a, b) => b - a);
    roc.clear();
    for (let i = 0; i < nn; i++) for (let j = 0; j < np; j++) {
      const col = ps[j] > ns[i] ? alpha(C.green, 0.35) : ps[j] === ns[i] ? alpha(C.gray, 0.3) : alpha(C.red, 0.2);
      roc.line([[i / nn, j / np], [(i + 1) / nn, j / np], [(i + 1) / nn, (j + 1) / np], [i / nn, (j + 1) / np]], { fill: col, color: '#bbb', width: 1 });
    }
    roc.axes({ grid: false });
    const levels = [...new Set([...ps, ...ns])].sort((a, b) => b - a), path = [[0, 0]];
    let tp = 0, fp = 0;
    for (const s of levels) { tp += ps.filter((v) => v === s).length; fp += ns.filter((v) => v === s).length; path.push([fp / nn, tp / np]); }
    roc.line(path, { color: C.base, width: 3 });
    const tpr = ps.filter((v) => v > t).length / np, fpr = ns.filter((v) => v > t).length / nn;
    roc.point(fpr, tpr, { color: C.black, r: 5 });
    roc.tag(1, 0, `AUC = ${good}/${np * nn} = ${fmt(good / (np * nn), 3)}`, { align: 'right', baseline: 'bottom', size: 12, border: C.base });
    roc.tag(Math.min(fpr + 0.03, 0.7), Math.max(tpr - 0.03, 0.12), `θ = ${fmt(t)}: (${fmt(fpr, 2)}, ${fmt(tpr, 2)})`, { baseline: 'top', size: 10 });
    top.tag(1, 1.6, `${good} of ${np} × ${nn} = ${np * nn} pairs in the right order`, { align: 'right', baseline: 'top', size: 11, color: C.darkgreen });
    ui.readout.textContent = '';
  }
  load(); draw();
}
