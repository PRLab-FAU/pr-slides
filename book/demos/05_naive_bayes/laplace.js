// Zero counts and Laplace smoothing (Geek Breaks "Zero counts (1/3)" and "(2/3)"): Bernoulli naive Bayes for spam
// filtering with a three-word vocabulary. Defaults = toy data of the slides: m_y = 10 mails per class,
// spam (free 8, winner 6, meeting 0), ham (free 2, winner 1, meeting 5); the mail contains all three words.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, legend, fmt } = PR;
  const ui = layout(el, {
    title: 'Bernoulli naive Bayes: one zero count vetoes a class',
    caption: 'Bars: estimates p̂(xᵢ = 1|y) for spam (orange) and ham (blue). Sliders: in how many of the m_y training mails ' +
      'of each class the word occurs. Tick the words that occur in the new mail; a word that does not occur contributes ' +
      'the factor 1 − p̂. Equal priors.',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 280, xlim: [0, 3], ylim: [0, 1.08], ylabel: 'p̂(xᵢ = 1 | y)' });
  legend(ui.stage, [[C.orange, 'spam', 's'], [C.base, 'ham', 's']]);
  const W = ['free', 'winner', 'meeting'];
  const lap = checkbox(ui.controls, 'Laplace smoothing (n + 1)/(m + 2)', false, draw);
  const m = slider(ui.controls, 'm_y (mails per class)', { min: 1, max: 50, step: 1, value: 10 }, draw);
  const init = [[8, 6, 0], [2, 1, 5]];
  const n = [0, 1].map((c) => W.map((w, i) => slider(ui.controls, `${w} in ${c ? 'ham' : 'spam'}`, { min: 0, max: 50, step: 1, value: init[c][i] }, draw)));
  const occ = W.map((w) => checkbox(ui.controls, `mail contains “${w}”`, true, draw));
  function draw() {
    const M = m.get(), L = lap.get();
    const cnt = n.map((row) => row.map((s) => { if (s.get() > M) s.set(M); return s.get(); }));
    const p = cnt.map((row) => row.map((k) => (L ? (k + 1) / (M + 2) : k / M)));
    plot.clear(); plot.axes({ xticks: [] });
    W.forEach((w, i) => {
      [0, 1].forEach((c) => {
        const x0 = i + 0.18 + c * 0.32, col = c ? C.base : C.orange;
        plot.line([[x0, 0], [x0 + 0.3, 0], [x0 + 0.3, p[c][i]], [x0, p[c][i]]], { color: col, width: 1, fill: PR.alpha(col, 0.6) });
        plot.text(x0 + 0.15, p[c][i] + 0.01, fmt(p[c][i], 2), { size: 10, align: 'center', baseline: 'bottom' });
      });
      plot.text(i + 0.5, 0, (occ[i].get() ? '✓ ' : '✗ ') + w, { size: 12, align: 'center', baseline: 'top' });
    });
    const like = p.map((row) => row.reduce((s, v, i) => s * (occ[i].get() ? v : 1 - v), 1));
    const post = like[0] + like[1] > 0 ? like[0] / (like[0] + like[1]) : NaN;
    ui.readout.textContent = `likelihood spam ${fmt(like[0])}, ham ${fmt(like[1])}  --  p(spam | mail) = ` +
      (isNaN(post) ? 'undefined (both 0)' : fmt(post)) + (like[0] === 0 && like[1] > 0 ? '  (vetoed by a zero estimate)' : '');
  }
  draw();
}
