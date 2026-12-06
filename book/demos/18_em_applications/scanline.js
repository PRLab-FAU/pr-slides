// The multiplicative bias field on a 1-D scanline, in the linear and in the log domain
// (slides: "Bias Field Model", "Bias Field Model: A 1-D Scanline", Geek Break "Why take the logarithm? (1/2)").
// CSF/GM/WM/GM/CSF with X~ = 1.0, 1.8, 3.0; B(s) = exp(A sin(pi (s - 30) / 100)), A = 0.3 on the slide.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, rng, fmt, legend, column, trace } = PR;
  const ui = layout(el, {
    title: 'Bias field on a scanline: products become sums',
    caption: 'Gray: true tissue profile X̃ (CSF 1.0, GM 1.8, WM 3.0) or log X̃. Orange: the bias B(s) or β(s) = log B(s). ' +
      'Blue: the observation X = X̃·B or Y = log X = log X̃ + β. Drag the black probe along the scanline; its value is written next to it. ' +
      'Right: the CSF–GM gap at every position s (dashed: the probe) -- it changes with the bias in the linear domain (blue), ' +
      'but is log 1.8 = 0.588 everywhere in the log domain (green).',
  });
  const plot = new Plot(ui.stage, { width: 470, height: 300, xlim: [0, 100], ylim: [0, 4.4], xlabel: 's', ylabel: 'intensity' });
  const col = column(ui.stage);
  const gap = trace(col, { width: 300, height: 200, xlabel: 's', ylabel: 'CSF–GM gap' });
  legend(ui.stage, [[C.gray, 'true X̃', '-'], [C.orange, 'bias', '-'], [C.base, 'observed', '-']]);
  const tissue = (s) => (s < 12 || s >= 88 ? 0 : s < 32 || s >= 68 ? 1 : 2);
  const XT = [1.0, 1.8, 3.0], NAMES = ['CSF', 'GM', 'WM'];
  const noise = (() => { const r = rng(5); return Array.from({ length: 101 }, () => r.normal()); })();
  const logd = checkbox(ui.controls, 'log domain', false, draw);
  const sa = slider(ui.controls, 'bias amplitude A', { min: 0, max: 0.6, step: 0.01, value: 0.3 }, draw);
  const sn = slider(ui.controls, 'noise (std of log X)', { min: 0, max: 0.1, step: 0.005, value: 0 }, draw);
  let probe = 90;
  plot.draggable(() => [probe, logd.get() ? -0.3 : 0.2], (x) => { probe = Math.round(x); });
  plot.onDrag(draw);
  plot.onClick((x) => { probe = Math.max(0, Math.min(100, Math.round(x))); draw(); });
  function draw() {
    const A = sa.get(), L = logd.get(), beta = (s) => A * Math.sin(Math.PI * (s - 30) / 100);
    plot.setLimits([0, 100], L ? [-0.4, 1.6] : [0, 4.4]);
    plot.clear(); plot.axes();
    const S = Array.from({ length: 101 }, (_, s) => s);
    const tv = (s) => (L ? Math.log(XT[tissue(s)]) : XT[tissue(s)]);
    plot.line(S.flatMap((s) => [[s, tv(s)], [s + 1, tv(s)]]).slice(0, -1), { color: C.gray, width: 2 });
    plot.fn((s) => (L ? beta(s) : Math.exp(beta(s))), { color: C.orange, width: 2 });
    const obs = S.map((s) => { const y = Math.log(XT[tissue(s)]) + beta(s) + sn.get() * noise[s]; return [s, L ? y : Math.exp(y)]; });
    plot.line(obs, { color: C.base, width: 2.5 });
    const yb = L ? -0.3 : 0.2;
    plot.line([[probe, yb], [probe, L ? 1.6 : 4.4]], { color: C.black, width: 1, dash: [3, 3] });
    plot.point(probe, yb, { color: C.black, r: 6 });
    const B = Math.exp(beta(probe)), k = tissue(probe), v = L ? Math.log(XT[k] * B) : XT[k] * B;
    plot.tag(probe + (probe > 70 ? -1.5 : 1.5), v, `${NAMES[k]}: ${L ? 'Y' : 'X'} = ${fmt(v)}`, { align: probe > 70 ? 'right' : 'left', baseline: 'bottom', border: C.gray });
    // the CSF-GM gap over the scanline: 0.8 B(s) linear, log 1.8 in the log domain
    gap.update([{ points: S.map((s) => [s, 0.8 * Math.exp(beta(s))]), color: C.base },
      { points: S.map((s) => [s, Math.log(1.8)]), color: C.green }], { mark: probe, xlim: [0, 100], ylim: [0, 1.75] });
    gap.plot.tag(probe, 0.8 * B, `linear ${fmt(0.8 * B)}`, { color: C.base, align: probe > 60 ? 'right' : 'left', baseline: 'bottom' });
    gap.plot.tag(2, 0.58, 'log: 0.588', { color: C.darkgreen, baseline: 'top' });
    ui.readout.textContent = `s = ${probe}: ${NAMES[k]}, X̃ = ${XT[k]}, B = ${fmt(B)}, X = ${fmt(XT[k] * B)}, Y = ${fmt(Math.log(XT[k] * B))}`;
  }
  draw();
}
