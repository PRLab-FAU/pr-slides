// Lagrangian and dual function of minimize x² s.t. 1 - x ≤ 0 (slides "Lagrange Dual Function (cont.)" and
// "The Lagrange Dual Problem (cont.)"): L(x, λ) = x² + λ(1 - x), g(λ) = λ - λ²/4, d* = g(2) = 1 = p*.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Primal view and dual view of  minimize x²  s.t.  1 - x ≤ 0',
    caption: 'Left (primal view): f₀(x) = x² (blue), the infeasible region x < 1 (gray), and L(x, λ) = x² + λ(1 - x) for the ' +
      'chosen λ (orange); its minimum (dot) is g(λ). Right (dual view): for every fixed x, L(x, ·) is a straight line in λ (gray); ' +
      'the dual function g(λ) (blue) is their lower envelope. The line of the chosen x is orange. Dashed: p* = 1; red: the gap ' +
      'p* - g(λ) at the chosen λ.',
  });
  const P = new Plot(ui.stage, { width: 340, height: 320, xlim: [-1.5, 3.5], ylim: [-1, 6], xlabel: 'x', ylabel: 'value' });
  const D = new Plot(ui.stage, { width: 340, height: 320, xlim: [0, 5], ylim: [-1.5, 4], xlabel: 'λ', ylabel: 'value' });
  const lam = slider(ui.controls, 'λ', { min: 0, max: 5, step: 0.05, value: 1 }, draw);
  const xs = slider(ui.controls, 'x (one line in the dual view)', { min: -1, max: 3, step: 0.05, value: 0 }, draw);
  const L = (x, l) => x * x + l * (1 - x), g = (l) => l - l * l / 4;
  // draw only inside the plot area
  function clipped(Q, f) { const c = Q.ctx; c.save(); c.beginPath(); c.rect(Q.m, Q.m, Q.W - 2 * Q.m, Q.H - 2 * Q.m); c.clip(); f(); c.restore(); }
  function draw() {
    const l = lam.get(), x0 = xs.get();
    P.clear();
    P.field((x) => (x < 1 ? alpha(C.gray, 0.15) : null), 5);
    P.axes({ origin: true });
    clipped(P, () => {
      P.fn((x) => x * x, { color: C.base, width: 2.5 });
      P.fn((x) => L(x, l), { color: C.orange, width: 2 });
    });
    P.line([[1, -1], [1, 6]], { color: C.gray, width: 1, dash: [4, 4] });
    P.point(l / 2, g(l), { color: C.orange, r: 5 });
    P.tag(l / 2, g(l) - 0.2, 'g(λ)', { align: 'center', baseline: 'top', size: 10, color: C.orange });
    P.point(1, 1, { color: C.black, r: 4, label: 'x* = 1' });
    P.point(x0, x0 * x0, { color: C.gray, shape: 'ring', r: 5 });
    D.clear().axes({ origin: true });
    clipped(D, () => {
      for (let x = -1; x <= 3.01; x += 0.5) D.fn((t) => L(x, t), { color: alpha(C.gray, 0.6), width: 1 });
      D.fn((t) => L(x0, t), { color: C.orange, width: 2.5 });
      D.fn(g, { color: C.base, width: 3 });
    });
    D.line([[0, 1], [5, 1]], { color: C.black, width: 1, dash: [6, 4] });
    D.line([[l, -1.5], [l, 4]], { color: C.gray, width: 1, dash: [3, 3] });
    if (1 - g(l) > 0.02) D.line([[l, g(l)], [l, 1]], { color: C.red, width: 4 });   // the duality gap at this λ
    D.point(l, g(l), { color: C.orange, r: 5 });
    D.point(2, 1, { color: C.black, r: 4 });
    D.tag(2, 1.15, 'λ* = 2', { align: 'center', baseline: 'bottom', size: 10 });
    D.tag(4.95, 1.15, 'p* = 1', { align: 'right', baseline: 'bottom', size: 10 });
    D.tag(0.1, 3.9, `g(${fmt(l)}) = ${fmt(g(l))} (at x = λ/2 = ${fmt(l / 2)}) ≤ p* = 1`, { baseline: 'top', color: C.base, border: C.base });
    D.tag(0.1, 3.4, `gap p* - g(λ) = ${fmt(1 - g(l))}`, { baseline: 'top', color: C.red });
    const feas = x0 >= 1;
    D.tag(0.1, 2.9, feas ? `x = ${fmt(x0)} feasible: slope 1 - x ≤ 0, a bound` : `x = ${fmt(x0)} infeasible: the line rises`, { baseline: 'top', size: 10, color: feas ? C.darkgreen : C.red, border: feas ? C.green : C.red });
    ui.readout.textContent = '';
  }
  draw();
}
