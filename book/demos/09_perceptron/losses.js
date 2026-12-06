// The perceptron loss next to the (0,1)-loss and the hinge loss (slide "Objective Function (cont.)").
export function mount(el, PR) {
  const { C, Plot, layout, slider, legend, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'Loss as a function of z = y (αᵀx + α₀)',
    caption: 'z > 0: correct side, z < 0: misclassified. Move the slider to see what each loss charges for one sample: ' +
      'the dots on the curves (left) and the bars (right).',
  });
  const left = column(ui.stage);
  const plot = new Plot(left, { width: 440, height: 280, xlim: [-2.5, 2.5], ylim: [-0.2, 3.2], xlabel: 'z', ylabel: 'loss' });
  legend(left, [[C.gray, '(0,1)-loss', '-'], [C.orange, 'hinge max(0, 1 − z)', '-'], [C.base, 'perceptron max(0, −z)', '-']]);
  const right = column(ui.stage);
  const cmp = bars(right, { width: 300, height: 280, ylabel: 'loss of this sample', ymax: 4.2 });
  const zs = slider(ui.controls, 'z', { min: -2.5, max: 2.5, step: 0.05, value: -1 }, draw);
  function draw() {
    const z = zs.get(), l01 = z <= 0 ? 1 : 0, hinge = Math.max(0, 1 - z), perc = Math.max(0, -z);
    plot.clear().axes({ origin: true });
    if (z > 0 && z < 1) plot.line([[0, -0.2], [1, -0.2], [1, 3.2], [0, 3.2]], { width: 0, fill: 'rgba(232,119,34,0.10)' });
    plot.line([[-2.5, 1], [0, 1], [0, 0], [2.5, 0]], { color: C.gray, width: 2 });
    plot.fn((t) => Math.max(0, 1 - t), { color: C.orange, width: 2 });
    plot.fn((t) => Math.max(0, -t), { color: C.base, width: 3 });
    plot.line([[z, -0.2], [z, 3.2]], { color: C.black, width: 1, dash: [3, 3] });
    plot.point(z, l01, { color: C.gray, r: 5 });
    plot.point(z, hinge, { color: C.orange, r: 5 });
    plot.point(z, perc, { color: C.base, r: 5 });
    plot.tag(2.5, 3.2, z <= 0 ? 'misclassified' : z < 1 ? 'correct, inside the margin' : 'correct, outside the margin',
      { align: 'right', baseline: 'top', color: z <= 0 ? C.red : z < 1 ? C.orange : C.darkgreen });
    cmp.update([{ label: '(0,1)', value: l01, color: C.gray }, { label: 'hinge', value: hinge, color: C.orange }, { label: 'perceptron', value: perc, color: C.base }]);
    ui.readout.textContent = z > 0 && z < 1 ? 'correct, but inside the margin: only the hinge loss complains' : '';
  }
  draw();
}
