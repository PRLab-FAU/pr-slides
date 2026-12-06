// Average loss / conditional risk (slides "Optimality of the Bayesian Classifier (cont.)"): AL(x, y) =
// sum_y' l(y, y') p(y'|x). With the (0,1)-loss AL(x, y) = 1 - p(y|x), so the minimum is the largest posterior.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Average loss of each decision',
    caption: 'Set the posteriors p(apple|x), p(pear|x), p(banana|x) (they are normalized to sum 1) and the cost of one ' +
      'particular mistake. Bars: AL(x, y) for deciding y; the green bar is the optimal decision. Gray ticks: 1 − p(y|x), ' +
      'which equals AL for the (0,1)-loss.',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 260, xlim: [0, 3], ylim: [0, 1.2], ylabel: 'AL(x, y)' });
  const NAMES = ['apple', 'pear', 'banana'];
  const ps = [0.6, 0.3, 0.1].map((v, i) => slider(ui.controls, `p(${NAMES[i]}|x)`, { min: 0, max: 1, step: 0.01, value: v }, draw));
  const cost = slider(ui.controls, 'l(apple, banana): decide apple, truth banana', { min: 1, max: 20, step: 0.5, value: 1 }, draw);
  button(ui.controls, 'Slide example', () => { [0.6, 0.3, 0.1].forEach((v, i) => ps[i].set(v)); cost.set(1); draw(); });
  function draw() {
    const raw = ps.map((s) => s.get()), sum = raw.reduce((a, b) => a + b, 0) || 1, p = raw.map((v) => v / sum);
    const l = (y, yt) => (y === yt ? 0 : y === 0 && yt === 2 ? cost.get() : 1);       // l(decision, truth)
    const AL = [0, 1, 2].map((y) => [0, 1, 2].reduce((s, yt) => s + l(y, yt) * p[yt], 0));
    const best = AL.indexOf(Math.min(...AL));
    const ymax = Math.max(1.2, 1.1 * Math.max(...AL));
    plot.setLimits([0, 3], [0, ymax]);
    plot.clear().axes({ xticks: [] });
    AL.forEach((a, y) => {
      const col = y === best ? C.green : C.base;
      plot.line([[y + 0.2, 0], [y + 0.2, a], [y + 0.8, a], [y + 0.8, 0]], { color: col, width: 1, fill: alpha(col, 0.55) });
      plot.line([[y + 0.12, 1 - p[y]], [y + 0.88, 1 - p[y]]], { color: C.gray, width: 2, dash: [4, 3] });
      plot.text(y + 0.5, a + 0.05 * ymax, fmt(a, 3), { align: 'center' });
      plot.text(y + 0.5, -0.07 * ymax, 'decide ' + NAMES[y], { align: 'center', size: 11 });
    });
    const terms = [0, 1, 2].map((y) => [0, 1, 2].filter((yt) => yt !== y).map((yt) => `${fmt(l(y, yt))}·${fmt(p[yt], 2)}`).join(' + '));
    ui.readout.textContent = `posteriors (${p.map((v) => fmt(v, 2)).join(', ')});  ` +
      terms.map((t, y) => `AL(${NAMES[y]}) = ${t} = ${fmt(AL[y], 3)}`).join(',  ') + `  →  decide ${NAMES[best]}`;
  }
  draw();
}
