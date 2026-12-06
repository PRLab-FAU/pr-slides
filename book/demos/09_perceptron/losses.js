// The perceptron loss next to the (0,1)-loss and the hinge loss (slide "Objective Function (cont.)").
export function mount(el, PR) {
  const { C, Plot, layout, slider, legend, fmt } = PR;
  const ui = layout(el, {
    title: 'Loss as a function of z = y (αᵀx + α₀)',
    caption: 'z > 0: correct side, z < 0: misclassified. Move the slider to see what each loss charges for one sample.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 280, xlim: [-2.5, 2.5], ylim: [-0.2, 3.2], xlabel: 'z', ylabel: 'loss' });
  legend(ui.stage, [[C.gray, '(0,1)-loss', '-'], [C.orange, 'hinge max(0, 1 − z)', '-'], [C.base, 'perceptron max(0, −z)', '-']]);
  const zs = slider(ui.controls, 'z', { min: -2.5, max: 2.5, step: 0.05, value: -1 }, draw);
  function draw() {
    const z = zs.get();
    plot.clear().axes({ origin: true });
    plot.line([[-2.5, 1], [0, 1], [0, 0], [2.5, 0]], { color: C.gray, width: 2 });
    plot.fn((t) => Math.max(0, 1 - t), { color: C.orange, width: 2 });
    plot.fn((t) => Math.max(0, -t), { color: C.base, width: 3 });
    plot.line([[z, -0.2], [z, 3.2]], { color: C.black, width: 1, dash: [3, 3] });
    ui.readout.textContent = `z = ${fmt(z)}:  (0,1)-loss ${z <= 0 ? 1 : 0},  hinge ${fmt(Math.max(0, 1 - z))},  perceptron ${fmt(Math.max(0, -z))}` +
      (z > 0 && z < 1 ? '  --  correct, but inside the margin: only the hinge loss complains' : '');
  }
  draw();
}
