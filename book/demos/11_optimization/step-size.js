// Step length on f(x) = x^2/2 (slides "Line Search Methods" and the three "Line Search Methods (cont.)" examples).
// Gradient step x^(k+1) = x^(k) - t^(k) f'(x^(k)) = (1 - t^(k)) x^(k), start x^(0) = 5.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, trace, column } = PR;
  const ui = layout(el, {
    title: 'Fixed, too large and shrinking step lengths',
    caption: 'Left: f(x) = x²/2 with the iterates (orange dots, connected in the order of the steps). Right: x⁽ᵏ⁾ against the ' +
      'iteration k, and f(x⁽ᵏ⁾) on a log scale. The schedule “halving” uses t⁽ᵏ⁺¹⁾ = t⁽ᵏ⁾/2.',
  });
  const left = new Plot(ui.stage, { width: 420, height: 320, xlim: [-6, 6], ylim: [-1, 18], xlabel: 'x', ylabel: 'f(x)' });
  const col = column(ui.stage);
  const right = new Plot(col, { width: 300, height: 155, xlim: [0, 30], ylim: [-6, 6], xlabel: 'k', ylabel: 'x⁽ᵏ⁾' });
  const fT = trace(col, { width: 300, height: 155, xlabel: 'k', ylabel: 'f(x⁽ᵏ⁾)', log: true });
  const mode = select(ui.controls, 'step length', [['fixed', 'fixed t'], ['half', 'halving t⁽ᵏ⁺¹⁾ = t⁽ᵏ⁾/2']], 'fixed', () => { t0.set(mode.get() === 'half' ? 0.5 : 0.25); draw(); }); mode.set('fixed');
  const t0 = slider(ui.controls, 't (or t⁽⁰⁾)', { min: 0.05, max: 2.2, step: 0.05, value: 0.25 }, draw);
  const K = slider(ui.controls, 'iterations', { min: 0, max: 30, step: 1, value: 18 }, draw);
  function draw() {
    const n = Math.round(K.get());
    let x = 5, t = t0.get();
    const xs = [x];
    for (let k = 0; k < n; k++) { x = x - t * x; xs.push(x); if (mode.get() === 'half') t /= 2; }
    const big = Math.max(...xs.map(Math.abs)) > 6.5;
    const R = big ? Math.min(1e6, Math.max(...xs.map(Math.abs)) * 1.1) : 6;
    left.setLimits([-R, R], [-0.05 * R * R / 2, R * R / 2 * 1.05]);
    right.setLimits([0, Math.max(n, 5)], [-R, R]);
    left.clear().axes({ origin: true });
    left.fn((v) => v * v / 2, { color: C.black, width: 2.5 });
    left.line(xs.map((v) => [v, v * v / 2]), { color: C.orange, width: 1.2 });
    xs.forEach((v, k) => left.point(v, v * v / 2, { color: k === xs.length - 1 ? C.red : C.orange, r: k === 0 ? 5 : 3.5 }));
    right.clear().axes({ origin: true });
    right.line(xs.map((v, k) => [k, v]), { color: C.base, width: 2 });
    xs.forEach((v, k) => right.point(k, v, { color: C.base, r: 3 }));
    let note;
    if (mode.get() === 'half') note = [`the step lengths sum to ${fmt(2 * t0.get())}:`, 'the iterates travel only a finite distance'];
    else {
      const q = 1 - t0.get();
      note = Math.abs(q) < 1e-9 ? ['t = 1: one step to the minimum'] : Math.abs(q) < 1 ? [`x: factor ${fmt(q)} per step${q < 0 ? ' (overshoots)' : ''}`, `f: factor ${fmt(q * q)} per step`]
        : Math.abs(q) === 1 ? ['factor −1: the iterates jump', 'back and forth forever'] : [`factor ${fmt(q)}: |1 − t| > 1, diverges`];
    }
    note.forEach((line, i) => left.tag(0, left.ylim[1] - i * 0.075 * (left.ylim[1] - left.ylim[0]), line, { align: 'center', baseline: 'top', color: C.darkgreen }));
    fT.update([{ values: xs.map((v) => Math.max(v * v / 2, 1e-30)), color: C.red }], { xlim: [0, Math.max(n, 5)] });
    const down = Math.abs(xs[n]) <= Math.abs(xs[0]);   // decreasing curve: the upper right corner is free, else the upper left
    fT.plot.tag(down ? fT.plot.xlim[1] : fT.plot.xlim[0] + 0.15 * (fT.plot.xlim[1] - fT.plot.xlim[0]), fT.plot.ylim[1], `f(x⁽${n}⁾) = ${fmt(xs[n] ** 2 / 2, 3)}`, { align: down ? 'right' : 'left', baseline: 'top', size: 10 });
    ui.readout.textContent = `x⁽${n}⁾ = ${fmt(xs[n], 4)},  f = ${fmt(xs[n] ** 2 / 2, 4)}`;
  }
  draw();
}
