// No Free Lunch in a table (slides "No Free Lunch", "Off-Training Set Error (cont.)"): training labels fixed, three
// off-training inputs x_a, x_b, x_c, all 2³ = 8 possible targets F. Averaged over all targets, every learner has 50 %
// off-training error; only an assumption about F (a prior over the targets) can make one learner better.
export function mount(el, PR) {
  const { C, Plot, layout, select, fmt, alpha, column, bars } = PR;
  const ui = layout(el, {
    title: 'Off-training-set error of two learners over all possible targets',
    caption: 'Rows: the 8 possible targets F on x_a, x_b, x_c. Green cell: the learner predicts F correctly, red: wrong. ' +
      'err: number of errors for this target. p(F): probability of the target under the chosen assumption. ' +
      'Right: the expected off-training error Σ_F p(F) err / 3 of both learners. ' +
      'Change the predictions of the learners and the assumption.',
  });
  const plot = new Plot(ui.stage, { width: 470, height: 330, xlim: [0, 12.6], ylim: [-0.4, 9.8], margin: 8 });
  const col = column(ui.stage);
  const cmp = bars(col, { width: 300, height: 220, ylabel: 'expected off-training error (%)', ymax: 100, format: (v) => fmt(v, 3) + ' %' });
  const pats = ['+++', '++−', '+−+', '+−−', '−++', '−+−', '−−+', '−−−'];
  const opts = pats.map((p) => [p, p.split('').join(' ')]);
  const L1 = select(ui.controls, 'A₁ predicts', opts, '+++', draw); L1.set('+++');
  const L2 = select(ui.controls, 'A₂ predicts', opts, '+−+', draw); L2.set('+−+');
  const prior = select(ui.controls, 'assumption about F', [['u', 'none: all 8 targets equally likely'], ['p', 'F = (+, +, +) has probability ½']], 'u', draw); prior.set('u');
  function draw() {
    const pF = pats.map((p) => (prior.get() === 'p' ? (p === '+++' ? 0.5 : 0.5 / 7) : 1 / 8));
    plot.clear();
    const cell = (x, y, s, col) => {
      plot.line([[x - 0.38, y - 0.4], [x + 0.38, y - 0.4], [x + 0.38, y + 0.4], [x - 0.38, y + 0.4]], { color: col || C.lightgray, width: 1, fill: col ? alpha(col, .3) : null });
      plot.text(x, y, s, { align: 'center', size: 13 });
    };
    const head = [[0.5, 'F'], [1.5, 'x_a'], [2.3, 'x_b'], [3.1, 'x_c'], [4.6, 'A₁: x_a'], [5.4, 'x_b'], [6.2, 'x_c'], [7.1, 'err'],
      [8.5, 'A₂: x_a'], [9.3, 'x_b'], [10.1, 'x_c'], [11.0, 'err'], [12.0, 'p(F)']];
    for (const [x, s] of head) plot.text(x, 9.3, s, { align: 'center', size: 11, color: C.gray });
    const tot = [0, 0], exp = [0, 0];
    pats.forEach((F, k) => {
      const y = 8.2 - k;
      plot.text(0.5, y, 'F' + (k + 1), { align: 'center', size: 12 });
      [...F].forEach((v, j) => cell(1.5 + 0.8 * j, y, v, null));
      [L1.get(), L2.get()].forEach((P, l) => {
        let e = 0;
        [...P].forEach((v, j) => { const ok = v === F[j]; if (!ok) e++; cell(4.6 + 3.9 * l + 0.8 * j, y, v, ok ? C.green : C.red); });
        plot.text(7.1 + 3.9 * l, y, String(e), { align: 'center', size: 13 });
        tot[l] += e; exp[l] += pF[k] * e;
      });
      plot.text(12.0, y, fmt(pF[k], 2), { align: 'center', size: 11 });
    });
    plot.text(0.5, 0.1, 'sum', { align: 'center', size: 12 });
    plot.text(7.1, 0.1, String(tot[0]), { align: 'center', size: 13 });
    plot.text(11.0, 0.1, String(tot[1]), { align: 'center', size: 13 });
    const e1 = 100 * exp[0] / 3, e2 = 100 * exp[1] / 3;
    cmp.update([{ label: 'A₁', sub: L1.get().split('').join(' '), value: e1, color: C.base, highlight: e1 < e2 - 1e-9 },
      { label: 'A₂', sub: L2.get().split('').join(' '), value: e2, color: C.orange, highlight: e2 < e1 - 1e-9 }]);
    cmp.plot.line([[0, 50], [2, 50]], { color: C.gray, width: 1, dash: [4, 3] });
    ui.readout.textContent = prior.get() === 'u' ? `${tot[0]} and ${tot[1]} errors in 24 cases: a coin flip, whatever they predict`
      : 'the learner whose predictions match the assumption wins';
  }
  draw();
}
