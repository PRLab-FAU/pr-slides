// The bootstrap (slides "Bootstrap", Geek Break "Bootstrap (1/3)-(3/3)", "Bootstrap (cont.)"): m = 20 draws from an
// exponential distribution (true variance θ = 1), estimator φ_m = sample variance with 1/m, B bootstrap sets drawn with
// replacement. μ_BS = mean of the replicates, σ²_BS their variance, bias_BS = μ_BS − φ_m(X); out-of-bag share ≈ e⁻¹.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, alpha, column, bars } = PR;
  const ui = layout(el, {
    title: 'Bootstrap replicates of the sample variance',
    caption: 'Top: histogram of the B replicates θ̂ᴮ_b; orange: φ_m(X) on the sample, blue: μ_BS, gray dashed: 2.5 % and 97.5 % ' +
      'quantiles (a percentile confidence interval), black dotted: the true θ = 1. Bottom: the sample; numbers: how often each ' +
      'sample is drawn in the first bootstrap set, green rings: out-of-bag samples of that set. Right: the bootstrap bias ' +
      '(shown as −bias) and the out-of-bag share, each next to its theoretical value.',
  });
  const left = column(ui.stage), right = column(ui.stage);
  const H = new Plot(left, { width: 460, height: 240, xlim: [0, 3.5], ylim: [0, 1], xlabel: 'bootstrap replicate θ̂ᴮ', ylabel: 'share' });
  const bBias = bars(right, { width: 300, height: 170, ylabel: '−bias of φ_m' });
  const bOob = bars(right, { width: 300, height: 170, ylabel: 'out-of-bag share (%)', ymax: 50 });
  const S = new Plot(left, { width: 460, height: 110, xlim: [0, 5], ylim: [-1, 1.2], xlabel: 'sample x_i', margin: 24 });
  const Bs = slider(ui.controls, 'B', { min: 10, max: 2000, step: 10, value: 1000, format: (v) => v.toFixed(0) }, () => { boot(); draw(); });
  let sseed = 36, bseed = 1, X = [], reps = [], oob = 0, first = [];
  button(ui.controls, 'New sample X', () => { sseed++; sample(); boot(); draw(); });
  button(ui.controls, 'New bootstrap draws', () => { bseed++; boot(); draw(); });
  const m = 20, vr = (v) => { const mu = v.reduce((s, a) => s + a, 0) / v.length; return v.reduce((s, a) => s + (a - mu) ** 2, 0) / v.length; };
  function sample() { const r = rng(sseed); X = Array.from({ length: m }, () => -Math.log(1 - r())); }
  function boot() {
    const r = rng(1000 + bseed), B = Bs.get(); reps = []; let out = 0;
    for (let b = 0; b < B; b++) {
      const cnt = new Array(m).fill(0), v = [];
      for (let k = 0; k < m; k++) { const i = r.int(m); cnt[i]++; v.push(X[i]); }
      if (b === 0) first = cnt;
      out += cnt.filter((c) => c === 0).length / m;
      reps.push(vr(v));
    }
    oob = out / B;
  }
  function draw() {
    const B = reps.length, pm = vr(X), mu = reps.reduce((s, a) => s + a, 0) / B;
    const sd = Math.sqrt(reps.reduce((s, a) => s + (a - mu) ** 2, 0) / (B - 1));
    const sorted = [...reps].sort((a, b) => a - b), q = (p) => sorted[Math.min(B - 1, Math.floor(p * B))];
    const xmax = Math.max(3.5, sorted[B - 1] * 1.05), nb = 35, h = xmax / nb, cnt = new Array(nb).fill(0);
    for (const v of reps) cnt[Math.min(nb - 1, Math.floor(v / h))]++;
    H.setLimits([0, xmax], [0, Math.max(...cnt) / B * 1.45]);
    H.clear().axes();
    cnt.forEach((n, b) => H.line([[b * h, 0], [b * h, n / B], [(b + 1) * h, n / B], [(b + 1) * h, 0]], { color: C.base, width: 0, fill: alpha(C.base, .45) }));
    const vline = (x, opt) => H.line([[x, 0], [x, H.ylim[1]]], opt);
    vline(1, { color: C.black, width: 1.5, dash: [2, 3] });
    vline(q(0.025), { color: C.gray, width: 1.5, dash: [5, 4] }); vline(q(0.975), { color: C.gray, width: 1.5, dash: [5, 4] });
    vline(pm, { color: C.orange, width: 2.5 }); vline(mu, { color: C.blue, width: 2.5 });
    S.setLimits([0, Math.max(5, ...X) * 1.05], [-1, 1.2]);
    S.clear().axes({ grid: false, yticks: [] });
    X.forEach((x, i) => {
      S.point(x, 0, { color: C.base, r: 4, ring: first[i] === 0 ? C.green : null });
      if (first[i] > 0) S.text(x, 0.55 + 0.35 * (i % 2), first[i] + '×', { size: 10, align: 'center' });
    });
    // values next to the lines: φ_m and μ_BS on opposite sides, the interval at the top
    const yt = H.ylim[1], lo = Math.min(pm, mu), hi = Math.max(pm, mu);
    H.tag(lo - 0.02 * xmax, yt * 0.8, `${mu <= pm ? 'μ_BS' : 'φ_m(X)'} = ${fmt(lo)}`, { align: 'right', color: mu <= pm ? C.blue : C.orange, size: 10 });
    H.tag(hi + 0.02 * xmax, yt * 0.8, `${mu <= pm ? 'φ_m(X)' : 'μ_BS'} = ${fmt(hi)}`, { color: mu <= pm ? C.orange : C.blue, size: 10 });
    H.tag((q(0.025) + q(0.975)) / 2, yt * 0.98, `95 %: [${fmt(q(0.025))}, ${fmt(q(0.975))}],  σ_BS = ${fmt(sd)}`, { align: 'center', baseline: 'top', size: 10, color: C.gray, border: C.lightgray });
    bBias.update([{ label: '−bias_BS', value: pm - mu, color: C.blue }, { label: 'theory φ_m/m', value: pm / m, color: C.gray }]);
    bOob.update([{ label: 'measured', value: 100 * oob, color: C.green }, { label: 'theory (1 − 1/m)^m', value: 100 * (1 - 1 / m) ** m, color: C.gray }]);
    ui.readout.textContent = '';
  }
  sample(); boot(); draw();
}
