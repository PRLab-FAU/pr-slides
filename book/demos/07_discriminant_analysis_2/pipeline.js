// LDA as a two-step pipeline (slide "LDA as a Two-Step Pipeline"): step 1 whitens the joint class-centred
// covariance (Φ₁ = D^(-1/2) Uᵀ), step 2 is a PCA of the whitened centroids (K = 2: the line through them).
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, checkbox, rng, la, fmt, alpha, bars } = PR;
  const ui = layout(el, {
    title: 'LDA = within-class whitening + PCA of the centroids',
    caption: 'Left: original features, two classes sharing one tilted covariance (ellipses: 1σ, estimated). Blue arrow: the overall LDA ' +
      'direction Φᵀ in the original space. Right: after step 1 (Φ₁ = D^(−1/2)Uᵀ) the classes are round; step 2 projects onto the line ' +
      'through the whitened centroids (blue). Black: the decision threshold halfway between the projected means. Bottom left: histogram ' +
      'of the projections Φx (minus the threshold) -- red: training errors. Bottom right: eigenvalues of the within-class covariance ' +
      'before and after step 1.',
  });
  const opt = { width: 330, height: 330, equal: true };
  const L = new Plot(ui.stage, { ...opt, xlim: [-4, 5], ylim: [-4, 5], xlabel: 'x₁', ylabel: 'x₂' });
  const R = new Plot(ui.stage, { ...opt, xlim: [-5, 5], ylim: [-5, 5], xlabel: "x'₁", ylabel: "x'₂" });
  const H = new Plot(ui.stage, { width: 330, height: 180, xlim: [-5, 5], ylim: [0, 1], xlabel: 'Φx − threshold', ylabel: 'count' });
  const B = bars(ui.stage, { width: 330, height: 180, ylabel: 'eigenvalues of Σ_within' });
  const tilt = slider(ui.controls, 'tilt (°)', { min: 0, max: 180, step: 1, value: 35 }, draw);
  const elong = slider(ui.controls, 'elongation', { min: 1, max: 5, step: 0.1, value: 3 }, draw);
  const proj = checkbox(ui.controls, 'show step 2 (projection)', true, draw);
  let seed = 3;
  button(ui.controls, 'New sample', () => { seed++; draw(); });
  const MU = [[0, 0.8], [1.6, -0.4]];
  function data() {
    const r = rng(seed), t = tilt.get() * Math.PI / 180, c = Math.cos(t), s = Math.sin(t), e = elong.get();
    const S = [[e * e * c * c + s * s, (e * e - 1) * c * s], [(e * e - 1) * c * s, e * e * s * s + c * c]].map((row) => row.map((v) => v * 0.25));
    return MU.map((m) => Array.from({ length: 50 }, () => r.gauss2(m, S)));
  }
  function draw() {
    const X = data();
    const mus = X.map((P) => la.mean(P));
    const centred = X.flatMap((P, k) => P.map((p) => la.sub(p, mus[k])));
    const Sig = la.cov(centred, [0, 0]);                 // joint class-centred covariance
    const { values: D, vectors: U } = la.eigSym(Sig);
    const Phi1 = U.map((u, i) => la.scale(u, 1 / Math.sqrt(D[i])));   // rows: D^(-1/2) Uᵀ
    const W = (p) => la.matvec(Phi1, p);
    const m1 = W(mus[0]), m2 = W(mus[1]), dm = la.sub(m2, m1), n = Math.hypot(...dm), phi2 = la.scale(dm, 1 / n);
    const Phi = la.matvec(la.T(Phi1), phi2);             // overall Φ = Φ₂Φ₁ as a vector in the original space
    const thr = la.dot(phi2, la.scale(la.add(m1, m2), 0.5));
    // left: original
    L.clear(); L.axes();
    X.forEach((P, k) => P.forEach((p) => L.point(p[0], p[1], { color: k ? C.orange : C.base, shape: k ? 's' : 'o', r: 3 })));
    X.forEach((P, k) => L.ellipse(mus[k], la.cov(P, mus[k]), 1, { color: k ? C.orange : C.base, width: 1.5 }));
    L.hyperplane(Phi, -thr, { color: C.black, width: 2 });
    const mid = la.scale(la.add(mus[0], mus[1]), 0.5), Pn = la.scale(Phi, 1.5 / Math.hypot(...Phi));
    L.arrow(mid, la.add(mid, Pn), { color: C.blue, label: 'Φᵀ' });
    // right: whitened
    const cw = la.scale(la.add(m1, m2), 0.5); R.setLimits([cw[0] - 4.5, cw[0] + 4.5], [cw[1] - 4.5, cw[1] + 4.5], true);
    R.clear(); R.axes();
    const WX = X.map((P) => P.map(W));
    WX.forEach((P, k) => P.forEach((p) => R.point(p[0], p[1], { color: alpha(k ? C.orange : C.base, proj.get() ? .45 : 1), shape: k ? 's' : 'o', r: 3 })));
    WX.forEach((P, k) => R.ellipse(la.mean(P), la.cov(P), 1, { color: k ? C.orange : C.base, width: 1.5 }));
    if (proj.get()) {
      R.line([la.sub(m1, la.scale(phi2, 8)), la.add(m1, la.scale(phi2, 8))], { color: C.blue, width: 2 });
      WX.forEach((P, k) => P.forEach((p) => { const q = la.add(m1, la.scale(phi2, la.dot(la.sub(p, m1), phi2))); R.point(q[0], q[1], { color: k ? C.orange : C.base, shape: k ? 's' : 'o', r: 2.5 }); }));
      R.hyperplane(phi2, -thr, { color: C.black, width: 2 });
    }
    [m1, m2].forEach((m, k) => R.point(m[0], m[1], { shape: '+', color: C.black, r: 7, label: `μ'${k + 1}` }));
    const within = la.cov(WX.flatMap((P) => { const m = la.mean(P); return P.map((p) => la.sub(p, m)); }), [0, 0]);
    let err = 0; X.forEach((P, k) => P.forEach((p) => { if ((la.dot(Phi, p) > thr) !== (k === 1)) err++; }));
    R.tag(R.xlim[0], R.ylim[1], `‖μ'₂ − μ'₁‖ = ${fmt(n)}`, { baseline: 'top' });
    // histogram of the 1-D LDA feature; the within-class spread along it is 1 after whitening
    const span = n / 2 + 4, bw = 0.4, nb = Math.ceil(2 * span / bw), cnt = [new Array(nb).fill(0), new Array(nb).fill(0)], bad = [new Array(nb).fill(0), new Array(nb).fill(0)];
    X.forEach((P, k) => P.forEach((p) => {
      const u = la.dot(Phi, p) - thr, b = Math.floor((u + span) / bw);
      if (b >= 0 && b < nb) { cnt[k][b]++; if ((u > 0) !== (k === 1)) bad[k][b]++; }
    }));
    const hmax = Math.max(...cnt[0].map((c, b) => c + cnt[1][b])) * 1.35 + 1;
    H.setLimits([-span, span], [0, hmax]); H.clear(); H.axes({ grid: false });
    for (let b = 0; b < nb; b++) {
      const x0 = -span + b * bw; let y = 0;
      for (const k of [0, 1]) {
        if (!cnt[k][b]) continue;
        const col = k ? C.orange : C.base;
        H.line([[x0, y], [x0, y + cnt[k][b]], [x0 + bw, y + cnt[k][b]], [x0 + bw, y]], { color: col, width: 1, fill: alpha(col, .5) });
        if (bad[k][b]) H.line([[x0, y], [x0, y + bad[k][b]], [x0 + bw, y + bad[k][b]], [x0 + bw, y]], { color: C.red, width: 1, fill: alpha(C.red, .6) });
        y += cnt[k][b];
      }
    }
    H.line([[0, 0], [0, hmax]], { color: C.black, width: 2 });
    H.tag(span, hmax, `training errors: ${err}/100`, { align: 'right', baseline: 'top', color: err ? C.red : C.darkgreen });
    const Ew = la.eigSym(within).values;
    B.update([{ label: 'before: λ₁', value: D[0], color: C.gray }, { label: 'before: λ₂', value: D[1], color: C.gray },
      { label: 'after: λ₁', value: Ew[0], color: C.blue, highlight: true }, { label: 'after: λ₂', value: Ew[1], color: C.blue, highlight: true, sub: '≈ I' }]);
    ui.readout.textContent = '';
  }
  draw();
}
