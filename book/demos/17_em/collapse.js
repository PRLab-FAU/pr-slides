// The GMM log-likelihood is unbounded: a component collapsing onto one sample
// (slides: Geek Break "Infinite likelihood (1/2)" and "(2/2)").
// 7 samples; 0.5 N(x; 1.771, 2.052^2) + 0.5 N(x; c, sigma^2) with c on a sample; sensible EM solution L = -11.91.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, checkbox, fmt, gaussPdf, linspace } = PR;
  const ui = layout(el, {
    title: 'A component on one sample: L grows without bound',
    caption: 'Left: the mixture density p(x) (blue) for the chosen width σ of component 2; black ticks: the 7 samples. ' +
      'Right: L as a function of the width (narrower to the right); green dashed: the sensible EM solution L = −11.91; ' +
      'red dot: the current σ. With the variance floor the width cannot go below 0.1.',
  });
  const left = new Plot(ui.stage, { width: 340, height: 300, xlim: [-2, 5.5], ylim: [0, 2.3], xlabel: 'x', ylabel: 'p(x)' });
  const right = new Plot(ui.stage, { width: 340, height: 300, xlim: [-0.4, 5], ylim: [-18, -6], xlabel: '−log₁₀ σ  (narrower →)', ylabel: 'L' });
  const X = [-1.2, -0.5, 0.3, 2.5, 3.1, 3.8, 4.4];
  const cs = select(ui.controls, 'component 2 sits on', X.map((v) => [String(v), `x = ${v}`]), '2.5', draw);
  const sl = slider(ui.controls, 'log₁₀ σ', { min: -5, max: 0.4, step: 0.05, value: -1, format: (v) => `${fmt(v)} (σ = ${fmt(10 ** v)})` }, draw);
  const fl = checkbox(ui.controls, 'variance floor σ ≥ 0.1', false, draw);
  const dens = (x, c, s) => 0.5 * gaussPdf(x, 1.771, 2.052) + 0.5 * gaussPdf(x, c, s);
  const L = (c, s) => X.reduce((a, x) => a + Math.log(dens(x, c, s)), 0);
  function draw() {
    const c = +cs.get(), floorOn = fl.get();
    const sig = Math.max(10 ** sl.get(), floorOn ? 0.1 : 0);
    left.clear(); left.axes();
    left.fn((x) => Math.min(dens(x, c, sig), 2.3), { color: C.base, width: 2.5 }, 1500);
    if (sig < 0.05) left.line([[c, 0], [c, 2.3]], { color: C.base, width: 2.5 });   // spike narrower than a pixel
    X.forEach((x) => left.line([[x, 0], [x, 0.12]], { color: C.black, width: 2 }));
    right.clear(); right.axes();
    const grid = linspace(-0.4, 5, 200);
    right.line(grid.map((g) => [g, L(c, Math.max(10 ** -g, floorOn ? 0.1 : 0))]), { color: C.base, width: 2.5 });
    right.line([[-0.4, -11.91], [5, -11.91]], { color: C.darkgreen, width: 1.5, dash: [6, 4] });
    right.text(4.9, -11.4, 'EM solution −11.91', { color: C.darkgreen, align: 'right' });
    const Lc = L(c, sig);
    right.point(-Math.log10(sig), Math.min(Math.max(Lc, -18), -6), { color: C.red, r: 5 });
    ui.readout.textContent = `σ = ${fmt(sig)}: peak height ≈ ${fmt(dens(c, c, sig))},  L = ${fmt(Lc, 4)}` +
      (Lc > -11.91 ? '  -- the degenerate spike beats the sensible solution!' : '  -- below the EM solution');
  }
  draw();
}
