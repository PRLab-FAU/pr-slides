// Slater's condition, curved vs. flat walls (Geek Breaks "When Slater fails (1/3)" and "(3/3) Flat walls are safe"):
// minimize x s.t. x² ≤ r (curved) or -r ≤ x ≤ r (two affine constraints). For r = 0 the feasible set is {0} in both
// cases; the curved version has no strictly feasible point and its dual optimum is not attained.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'How much room does strong duality need?  minimize x  s.t. a "wall" of width r',
    caption: 'Left: objective f₀(x) = x (blue), constraint function(s) (orange; feasible where ≤ 0), feasible set (green bar) ' +
      'and the optimum x* (black). Right: the dual function g(λ) and p* (dashed). Curved wall: g(λ) = -1/(4λ) - λr, ' +
      'its maximum sits at λ* = 1/(2√r) and runs away to infinity for r → 0. Flat walls: two multipliers, stationarity forces ' +
      'λ₂ = 1 + λ₁, so g = -r(1 + 2λ₁) is plotted over λ₁; the optimum λ₁ = 0, λ₂ = 1 exists for every r.',
  });
  const P = new Plot(ui.stage, { width: 330, height: 300, xlim: [-1.5, 1.5], ylim: [-1.5, 2], xlabel: 'x', ylabel: 'value' });
  const D = new Plot(ui.stage, { width: 340, height: 300, xlim: [0, 6], ylim: [-2, 0.5], xlabel: 'λ (curved) / λ₁ (flat)', ylabel: 'g' });
  const kind = select(ui.controls, 'constraint', [['curved', 'curved: x² - r ≤ 0'], ['flat', 'flat: x - r ≤ 0, -x - r ≤ 0']], 'curved', draw);
  const rs = slider(ui.controls, 'room r', { min: 0, max: 1, step: 0.01, value: 0.25 }, draw);
  function clipped(Q, f) { const c = Q.ctx; c.save(); c.beginPath(); c.rect(Q.m, Q.m, Q.W - 2 * Q.m, Q.H - 2 * Q.m); c.clip(); f(); c.restore(); }
  function draw() {
    const r = rs.get(), curved = kind.get() === 'curved';
    const half = curved ? Math.sqrt(r) : r, ps = -half;
    P.clear().axes({ origin: true });
    clipped(P, () => {
      P.fn((x) => x, { color: C.base, width: 2.5 });
      if (curved) P.fn((x) => x * x - r, { color: C.orange, width: 2 });
      else { P.fn((x) => x - r, { color: C.orange, width: 2 }); P.fn((x) => -x - r, { color: C.orange, width: 2, dash: [6, 4] }); }
    });
    P.line([[-half, 0], [half, 0]], { color: alpha(C.green, 0.7), width: 7 });
    P.point(-half, ps, { color: C.black, r: 5, label: 'x*' });
    D.clear().axes();
    D.line([[0, ps], [6, ps]], { color: C.black, width: 1.2, dash: [6, 4] });
    D.text(4.6, ps + 0.12, `p* = ${fmt(ps)}`, { size: 11 });
    let txt;
    if (curved) {
      clipped(D, () => D.fn((l) => -1 / (4 * l) - l * r, { color: C.orange, width: 2.5, domain: [0.02, 6] }));
      if (r > 0) {
        const ls = 1 / (2 * Math.sqrt(r));
        if (ls <= 6) D.point(ls, -Math.sqrt(r), { color: C.black, r: 5, label: 'λ*' });
        txt = `curved wall, r = ${fmt(r)}: strictly feasible point x = 0 (f₁(0) = -${fmt(r)} < 0), Slater holds. ` +
          `λ* = 1/(2√r) = ${fmt(ls)}, d* = ${fmt(-Math.sqrt(r))} = p*: zero gap, attained.`;
      } else {
        txt = 'curved wall, r = 0: feasible set {0}, no strictly feasible point -- Slater fails. g(λ) = -1/(4λ) → 0 = p* only for ' +
          'λ → ∞: d* = 0 is not attained, and KKT has no multiplier (1 + 2λ·0 ≠ 0).';
      }
    } else {
      D.fn((l) => -r * (1 + 2 * l), { color: C.orange, width: 2.5 });
      D.point(0, -r, { color: C.black, r: 5, label: 'λ₁* = 0, λ₂* = 1' });
      txt = `flat walls, r = ${fmt(r)}: g(λ₁, 1 + λ₁) = -r(1 + 2λ₁), maximal at λ₁ = 0, λ₂ = 1: d* = ${fmt(-r)} = p*. ` +
        (r === 0 ? 'Even without any room: for affine constraints feasibility suffices (refined Slater).' : 'Zero gap.');
    }
    ui.readout.textContent = txt;
  }
  draw();
}
