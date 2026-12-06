// Slater's condition, curved vs. flat walls (Geek Breaks "When Slater fails (1/3)" and "(3/3) Flat walls are safe"):
// minimize x s.t. x² ≤ r (curved) or -r ≤ x ≤ r (two affine constraints). For r = 0 the feasible set is {0} in both
// cases; the curved version has no strictly feasible point and its dual optimum is not attained.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'How much room does strong duality need?  minimize x  s.t. a "wall" of width r',
    caption: 'Left: objective f₀(x) = x (blue), constraint function(s) (orange; feasible where ≤ 0), feasible set (green bar) ' +
      'and the optimum x* (black). Right top: the dual function g(λ) and p* (dashed). Curved wall: g(λ) = -1/(4λ) - λr, ' +
      'its maximum sits at λ* = 1/(2√r) and runs away to infinity for r → 0. Flat walls: two multipliers, stationarity forces ' +
      'λ₂ = 1 + λ₁, so g = -r(1 + 2λ₁) is plotted over λ₁; the optimum λ₁ = 0, λ₂ = 1 exists for every r. Right bottom: the ' +
      'optimal multiplier over the room r for both versions (dashed: the current r).',
  });
  const P = new Plot(ui.stage, { width: 330, height: 330, xlim: [-1.5, 1.5], ylim: [-1.5, 2], xlabel: 'x', ylabel: 'value' });
  const col = column(ui.stage);
  const D = new Plot(col, { width: 340, height: 190, xlim: [0, 6], ylim: [-2, 0.5], xlabel: 'λ (curved) / λ₁ (flat)', ylabel: 'g' });
  const T = trace(col, { width: 340, height: 160, xlabel: 'room r', ylabel: 'optimal multiplier' });
  const kind = select(ui.controls, 'constraint', [['curved', 'curved: x² - r ≤ 0'], ['flat', 'flat: x - r ≤ 0, -x - r ≤ 0']], 'curved', draw);
  const rs = slider(ui.controls, 'room r', { min: 0, max: 1, step: 0.01, value: 0.25 }, draw);
  const LMAX = 6;
  const rr = Array.from({ length: 100 }, (_, k) => 0.01 * (k + 1));
  const curvedPts = rr.filter((r) => 1 / (2 * Math.sqrt(r)) <= LMAX).map((r) => [r, 1 / (2 * Math.sqrt(r))]);
  const flatPts = [[0, 1], [1, 1]];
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
    P.point(-half, ps, { color: C.black, r: 5 });
    P.tag(-half - 0.08, ps + 0.08, `x* = ${fmt(-half)}`, { align: 'right', baseline: 'bottom', size: 10 });
    const slater = !curved || r > 0;
    P.tag(0.45, 1.93, curved ? (r > 0 ? `Slater holds: f₁(0) = -${fmt(r)} < 0` : 'Slater fails: no x with f₁(x) < 0') :
      'affine walls: feasibility suffices', { align: 'center', baseline: 'top', size: 10, color: slater ? C.darkgreen : C.red, border: slater ? C.green : C.red });
    D.clear().axes({ yticks: [-2, -1.5, -1, -0.5, 0, 0.5] });
    D.line([[0, ps], [6, ps]], { color: C.black, width: 1.2, dash: [6, 4] });
    D.tag(5.95, ps + 0.06, `p* = ${fmt(ps)}`, { align: 'right', baseline: 'bottom', size: 10 });
    let txt;
    if (curved) {
      clipped(D, () => D.fn((l) => -1 / (4 * l) - l * r, { color: C.orange, width: 2.5, domain: [0.02, 6] }));
      if (r > 0) {
        const ls = 1 / (2 * Math.sqrt(r));
        if (ls <= 6) { D.point(ls, -Math.sqrt(r), { color: C.black, r: 5 }); D.tag(ls, -Math.sqrt(r) - 0.12, `λ* = ${fmt(ls)}`, { align: ls > 4.5 ? 'right' : 'center', baseline: 'top', size: 10 }); }
        else D.tag(5.95, -1.9, `λ* = ${fmt(ls)} (off the plot)`, { align: 'right', baseline: 'bottom', size: 10 });
        txt = `curved wall: λ* = 1/(2√r) = ${fmt(ls)}, d* = p* = ${fmt(-Math.sqrt(r))}, attained`;
      } else {
        D.tag(5.95, -1.9, 'λ* → ∞: d* = 0 is not attained', { align: 'right', baseline: 'bottom', size: 10, color: C.red, border: C.red });
        txt = 'curved wall, r = 0: d* = 0 is not attained, KKT has no multiplier';
      }
    } else {
      D.fn((l) => -r * (1 + 2 * l), { color: C.orange, width: 2.5 });
      D.point(0, -r, { color: C.black, r: 5 });
      D.tag(0.15, -r + 0.1, 'λ₁* = 0, λ₂* = 1', { baseline: 'bottom', size: 10 });
      txt = `flat walls: λ₁* = 0, λ₂* = 1, d* = p* = ${fmt(-r)}` + (r === 0 ? ' -- even without any room' : '');
    }
    // the optimal multiplier over r: curved λ* = 1/(2√r) runs away, flat λ₂* = 1 stays
    T.update([
      { points: curvedPts, color: curved ? C.orange : alpha(C.orange, 0.35) },
      { points: flatPts, color: curved ? alpha(C.base, 0.35) : C.base },
    ], { mark: r, xlim: [0, 1], ylim: [0, LMAX + 0.5] });
    const cur = curved ? (r > 0 ? 1 / (2 * Math.sqrt(r)) : Infinity) : 1;
    if (isFinite(cur) && cur <= LMAX) T.plot.point(r, cur, { color: C.black, r: 4 });
    else T.plot.tag(r + 0.02, LMAX, 'λ* → ∞', { baseline: 'top', size: 10, color: C.red });
    T.plot.tag(0.98, LMAX + 0.4, 'curved: λ* = 1/(2√r)', { align: 'right', baseline: 'top', size: 10, color: C.orange });
    T.plot.tag(0.98, 1.15, 'flat: λ₂* = 1', { align: 'right', baseline: 'bottom', size: 10, color: C.base });
    ui.readout.textContent = txt;
  }
  draw();
}
