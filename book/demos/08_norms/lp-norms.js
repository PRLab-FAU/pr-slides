// L_p norms and the limit p → ∞ (slides "Norms (cont.)", Geek Breaks "Why the maximum? (1/3)-(3/3)").
// ‖x‖_p = (Σ|x_i|^p)^(1/p), squeezed between M = max|x_i| and d^(1/p) M.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt } = PR;
  const ui = layout(el, {
    title: 'The L_p norm of a vector as a function of p',
    caption: 'Set the entries of x with the sliders (x₃ = 0 means d = 2, otherwise d = 3; the default is the slide example x = (3, 4)). Blue: ‖x‖_p for ' +
      'p = 0.25 … 16. Green: M = max|xᵢ| = ‖x‖_∞, orange dashed: the squeeze upper bound d^(1/p) M. For p < 1 (gray background) the ' +
      'formula is not a norm.',
  });
  const plot = new Plot(ui.stage, { width: 520, height: 320, xlim: [0, 16], ylim: [0, 12], xlabel: 'p', ylabel: '‖x‖_p' });
  const s = [slider(ui.controls, 'x₁', { min: -5, max: 5, step: 0.1, value: 3 }, draw),
    slider(ui.controls, 'x₂', { min: -5, max: 5, step: 0.1, value: 4 }, draw),
    slider(ui.controls, 'x₃', { min: -5, max: 5, step: 0.1, value: 0 }, draw)];
  const p = slider(ui.controls, 'p', { min: 0.25, max: 16, step: 0.05, value: 2 }, draw);
  button(ui.controls, 'Ties: x = (3, 3, 3)', () => { s.forEach((t) => t.set(3)); draw(); });
  const norm = (x, q) => Math.pow(x.reduce((a, v) => a + Math.pow(Math.abs(v), q), 0), 1 / q);
  const clipped = (P, f) => { const c = P.ctx; c.save(); c.beginPath(); c.rect(P.m, P.m, P.W - 2 * P.m, P.H - 2 * P.m); c.clip(); f(); c.restore(); };
  function draw() {
    const x = s.map((t) => t.get()), d = x[2] === 0 ? 2 : 3, xx = x.slice(0, d), M = Math.max(...xx.map(Math.abs));
    const top = Math.max(2, norm(xx, 0.25) > 40 ? 40 : norm(xx, 0.25), d * M) * 1.05;
    plot.setLimits([0, 16], [0, top]); plot.clear();
    plot.line([[0, 0], [1, 0], [1, top], [0, top]], { fill: 'rgba(0,0,0,0.05)', width: 0 });
    plot.axes();
    plot.line([[0, M], [16, M]], { color: C.green, width: 2 });
    clipped(plot, () => {
      plot.fn((q) => Math.pow(d, 1 / q) * M, { color: C.orange, width: 1.5, dash: [5, 4], domain: [0.25, 16] });
      plot.fn((q) => norm(xx, q), { color: C.base, width: 2.5, domain: [0.25, 16] });
    });
    const v = norm(xx, p.get());
    plot.point(p.get(), Math.min(v, top), { color: C.red, label: `‖x‖_${fmt(p.get())} = ${fmt(v)}` });
    const l0 = xx.filter((t) => t !== 0).length;
    ui.readout.textContent = `x = (${xx.map((t) => fmt(t)).join(', ')}):  ‖x‖₀ = ${l0} (non-zeros),  ‖x‖₁ = ${fmt(norm(xx, 1))},  ` +
      `‖x‖₂ = ${fmt(norm(xx, 2))},  ‖x‖₄ = ${fmt(norm(xx, 4))},  ‖x‖_∞ = ${fmt(M)}   (√d‖x‖₂ = ${fmt(Math.sqrt(d) * norm(xx, 2))} ≥ ‖x‖₁)`;
  }
  draw();
}
