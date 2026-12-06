// Why EM is slow: linear convergence with rate = fraction of missing information; Newton for comparison
// (slides: "Drawbacks of EM", Geek Break "EM's convergence (2/2) Why is it so slow?").
// m = 200 samples of 0.5 N(0, 1) + 0.5 N(theta, 1), only theta unknown, start at theta* + 1.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, legend } = PR;
  const ui = layout(el, {
    title: 'Convergence speed of EM vs. Newton',
    caption: 'Error |θ⁽ʲ⁾ − θ*| per iteration on a log scale (θ* = the ML estimate). EM (blue) is a straight line: the error ' +
      'shrinks by a fixed factor r each step -- the more the components overlap, the flatter the line. Newton (green dashed) ' +
      'is much faster near θ*, but from the same start it can run away (curve leaves the plot).',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 320, xlim: [0, 20], ylim: [-12, 1], xlabel: 'iteration j', ylabel: 'log₁₀ error' });
  legend(ui.stage, [[C.blue, 'EM', '-'], [C.green, 'Newton', '-']]);
  const st = slider(ui.controls, 'true separation θ', { min: 0.5, max: 5, step: 0.1, value: 4 }, draw);
  const so = slider(ui.controls, 'start offset θ⁽⁰⁾ − θ*', { min: -2, max: 2, step: 0.1, value: 1 }, draw);
  let seed = 1;
  button(ui.controls, 'New sample', () => { seed++; draw(); });
  const logN = (x, m) => -0.5 * (x - m) ** 2;
  const w2 = (x, t) => { const d = logN(x, 0) - logN(x, t); return d > 700 ? 0 : 1 / (1 + Math.exp(d)); };   // p(y = 2 | x; theta)
  function draw() {
    const r = rng(seed), th = st.get();
    const X = Array.from({ length: 200 }, (_, i) => r.normal(i % 2 ? th : 0, 1));
    const emStep = (t) => { let a = 0, b = 0; for (const x of X) { const w = w2(x, t); a += w * x; b += w; } return b > 0 ? a / b : t; };
    let ts = th;                                   // theta*: iterate EM to convergence
    for (let k = 0; k < 20000; k++) { const n = emStep(ts); if (Math.abs(n - ts) < 1e-14) { ts = n; break; } ts = n; }
    const t0 = ts + so.get();
    const em = [t0]; for (let j = 0; j < 20; j++) em.push(emStep(em[j]));
    const nt = [t0];                               // Newton on L(theta) = sum log(0.5 N(x;0) + 0.5 N(x;theta))
    for (let j = 0; j < 20; j++) {
      const t = nt[j]; let g = 0, h = 0;
      for (const x of X) { const w = w2(x, t), d = x - t; g += w * d; h += -w + w * (1 - w) * d * d; }
      const tn = t - g / h;
      if (!isFinite(tn) || Math.abs(tn) > 1e6) break;
      nt.push(tn);
    }
    const toPts = (seq) => seq.map((t, j) => [j, Math.log10(Math.max(Math.abs(t - ts), 1e-16))]).filter((p) => p[1] > -12.5);
    plot.clear(); plot.axes();
    const pe = toPts(em), pn = toPts(nt).map((p) => [p[0], Math.min(p[1], 1.5)]);
    plot.line(pe, { color: C.blue, width: 2.5 }); pe.forEach((p) => plot.point(p[0], p[1], { color: C.blue, r: 3 }));
    plot.line(pn, { color: C.green, width: 2, dash: [6, 4] }); pn.forEach((p) => plot.point(p[0], p[1], { color: C.green, r: 3 }));
    const e = em.map((t) => Math.abs(t - ts)), rate = e[6] > 1e-13 ? e[7] / e[6] : e[3] / Math.max(e[2], 1e-300);
    const nE = e.findIndex((v) => v < 1e-8);
    const diverged = nt.length < 21 || Math.abs(nt[nt.length - 1] - ts) > 1e-6;
    ui.readout.textContent = `θ* = ${fmt(ts, 4)},  EM rate r ≈ ${fmt(rate, 3)}  (${nE >= 0 ? nE : '> 20'} iterations to error < 10⁻⁸);  ` +
      `Newton: ${diverged ? 'does not converge to θ* from this start' : `error ${fmt(Math.abs(nt[3] - ts), 2)} after 3 steps`}`;
  }
  draw();
}
