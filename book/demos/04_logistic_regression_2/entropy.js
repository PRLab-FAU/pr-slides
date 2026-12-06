// Entropy, cross-entropy and Kullback-Leibler (Geek Breaks "Entropy", "Cross-entropy", "Kullback-Leibler"):
// truth p = (0.9, 0.1), model q = (0.5, 0.5): H(p) = 0.469, H(p,q) = 1, KL(p||q) = 0.531, KL(q||p) = 0.737 bit.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'Cross-entropy H(p, q) = entropy H(p) + KL(p ‖ q)',
    caption: 'Left: truth p (blue) and model q (orange) for the two outcomes y = 0 and y = 1. Right: H(p, q) in bits as a ' +
      'function of the model q(y=1); dashed: H(p), the lower bound reached at q = p. Set p(y=1) to 0 or 1 to get the ' +
      'one-hot "truth" of a single training sample: then H(p, q) is the log loss of that sample. Bottom left: the three ' +
      'quantities in bits -- H(p, q) is stacked from H(p) (gray) and KL(p ‖ q) (orange); KL(q ‖ p) differs.',
  });
  const left = column(ui.stage);
  const L = new Plot(left, { width: 300, height: 200, xlim: [-0.6, 1.6], ylim: [0, 1.25], xlabel: 'y', ylabel: 'probability' });
  const B = bars(left, { width: 300, height: 190, ylabel: 'bit', format: (v) => (v < 0 ? '∞' : fmt(v, 3)) });
  const R = new Plot(ui.stage, { width: 420, height: 320, xlim: [0, 1], ylim: [0, 3.5], xlabel: 'model q(y=1)', ylabel: 'H(p,q) [bit]' });
  const p = slider(ui.controls, 'truth p(y=1)', { min: 0, max: 1, step: 0.01, value: 0.1 }, draw);
  const q = slider(ui.controls, 'model q(y=1)', { min: 0.01, max: 0.99, step: 0.01, value: 0.5 }, draw);
  const lg = Math.log2, xlog = (a, b) => (a > 0 ? a * lg(b) : 0);      // 0 · log 0 = 0
  const H = (P) => -xlog(1 - P, 1 - P) - xlog(P, P);
  const CE = (P, Q) => -xlog(1 - P, 1 - Q) - xlog(P, Q);
  const KL = (P, Q) => CE(P, Q) - H(P);
  function draw() {
    const P = p.get(), Q = q.get();
    L.clear().axes({ xticks: [0, 1], yticks: [0, 0.5, 1] });
    [[0, 1 - P, 1 - Q], [1, P, Q]].forEach(([y, a, b]) => {
      L.line([[y - 0.32, 0], [y - 0.02, 0], [y - 0.02, a], [y - 0.32, a]], { color: C.base, width: 1, fill: C.base });
      L.line([[y + 0.02, 0], [y + 0.32, 0], [y + 0.32, b], [y + 0.02, b]], { color: C.orange, width: 1, fill: C.orange });
      L.text(y, Math.max(a, b) + 0.05, `−log₂q = ${fmt(-lg(y ? Q : 1 - Q), 3)}`, { align: 'center', size: 10 });
    });
    const top = Math.max(3.5, CE(P, Q) * 1.1);
    R.setLimits([0, 1], [0, top]);
    R.clear().axes();
    R.hyperplane([0, 1], -H(P), { color: C.gray, width: 1.5, dash: [5, 4] });
    R.fn((t) => { const v = CE(P, t); return v > top ? NaN : v; }, { color: C.base, width: 2.5, domain: [0.005, 0.995] });
    R.line([[Q, H(P)], [Q, CE(P, Q)]], { color: C.orange, width: 3 });
    R.point(Q, CE(P, Q), { color: C.black });
    R.tag(Q > 0.7 ? Q - 0.02 : Q + 0.02, (H(P) + CE(P, Q)) / 2, `KL(p‖q) = ${fmt(KL(P, Q))}`, { color: C.orange, align: Q > 0.7 ? 'right' : 'left' });
    R.tag(0.98, H(P), `H(p) = ${fmt(H(P))}`, { color: C.gray, align: 'right', baseline: H(P) > 0.4 * top ? 'top' : 'bottom' });
    const kqp = P > 0 && P < 1 ? KL(Q, P) : -1;      // −1: infinite (shown as ∞)
    B.update([
      { label: 'H(p)', value: H(P), color: C.gray },
      { label: 'H(p, q)', parts: [[H(P), C.gray], [KL(P, Q), C.orange]], highlight: true },
      { label: 'KL(p‖q)', value: KL(P, Q), color: C.orange },
      { label: 'KL(q‖p)', value: kqp, color: C.lightgray },
    ]);
    ui.readout.textContent = `H(p, q) = ${fmt(CE(P, Q))} bit = ${fmt(CE(P, Q) * Math.LN2)} nats`;
  }
  draw();
}
