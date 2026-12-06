// Ridge and lasso as balls touching the contours (slides "Ridge Regression and Unit Balls", "Lasso and Unit Balls").
// Data term ½‖Ax − b‖² = ½(x − x̂)ᵀH(x − x̂) + const with H = AᵀA = [[1, ρ], [ρ, 1]] (ρ = 0: circles as on the slides).
// Ridge: x = (H + λI)⁻¹Hx̂. Lasso: coordinate descent with soft thresholding.
export function mount(el, PR) {
  const { C, Plot, layout, slider, la, fmt, alpha, linspace } = PR;
  const ui = layout(el, {
    title: 'Ridge versus lasso: where does the ball touch the contours?',
    caption: 'Drag the least-squares solution x̂ (black). Left: ridge, right: lasso. Green: the contour line of the data term through ' +
      'the regularized solution (red); orange: the L₂ ball resp. L₁ diamond of the same size -- they touch there. Gray: the whole ' +
      'solution path for λ from 0 to ∞. The lasso path runs into a corner and stays on an axis: a coefficient is exactly 0.',
  });
  const opt = { width: 330, height: 300, xlim: [-1.5, 5], ylim: [-1.5, 4], equal: true, xlabel: 'x₁', ylabel: 'x₂' };
  const L = new Plot(ui.stage, opt), R = new Plot(ui.stage, opt);
  const lam = slider(ui.controls, 'λ', { min: 0, max: 6, step: 0.05, value: 2 }, draw);
  const rho = slider(ui.controls, 'correlation ρ of the columns', { min: -0.8, max: 0.8, step: 0.05, value: 0 }, draw);
  let xh = [4, 2];
  [L, R].forEach((P) => P.draggable(() => xh, (a, b) => { xh = [a, b]; draw(); }));
  const ridge = (H, l) => la.solve([[H[0][0] + l, H[0][1]], [H[1][0], H[1][1] + l]], la.matvec(H, xh));
  function lasso(H, l) {
    const g = la.matvec(H, xh); let x = [0, 0];
    for (let it = 0; it < 300; it++) for (let j = 0; j < 2; j++) {
      const z = g[j] - H[j][1 - j] * x[1 - j];
      x[j] = Math.sign(z) * Math.max(Math.abs(z) - l, 0) / H[j][j];
    }
    return x;
  }
  function panel(P, H, sol, path, ball) {
    const f = (a, b) => { const d = [a - xh[0], b - xh[1]]; return 0.5 * la.dot(d, la.matvec(H, d)); };
    P.clear(); P.axes({ origin: true });
    for (const c of [0.5, 2, 4.5, 8]) P.contour(f, c, { color: alpha(C.green, .3), width: 1, n: 70 });
    P.line(path, { color: C.gray, width: 1.5 });
    P.line(ball, { color: C.orange, width: 2, fill: alpha(C.orange, .12) });
    P.contour(f, f(sol[0], sol[1]), { color: C.green, width: 2, n: 120 });
    P.point(xh[0], xh[1], { color: C.black, label: 'x̂' });
    P.point(sol[0], sol[1], { color: C.red, r: 5 });
  }
  function draw() {
    const H = [[1, rho.get()], [rho.get(), 1]], l = lam.get();
    const grid = linspace(0, 1, 60).map((u) => u * u * 60);
    const xr = ridge(H, l), xl = lasso(H, l), r2 = Math.hypot(...xr), r1 = Math.abs(xl[0]) + Math.abs(xl[1]);
    panel(L, H, xr, grid.map((g) => ridge(H, g)).concat([[0, 0]]), linspace(0, 2 * Math.PI, 90).map((t) => [r2 * Math.cos(t), r2 * Math.sin(t)]));
    panel(R, H, xl, grid.map((g) => lasso(H, g)), [[r1, 0], [0, r1], [-r1, 0], [0, -r1], [r1, 0]]);
    ui.readout.textContent = `λ = ${fmt(l)}:  ridge x = (${fmt(xr[0])}, ${fmt(xr[1])}), ‖x‖₂ = ${fmt(r2)}   |   ` +
      `lasso x = (${fmt(xl[0])}, ${fmt(xl[1])}), ‖x‖₁ = ${fmt(r1)}, non-zeros: ${(xl[0] !== 0) + (xl[1] !== 0)}`;
  }
  draw();
}
