// Probabilities from a count table (slides "Bayesian Classifier (cont.)" with the coin table and "Bayes Rule at Work:
// Coins"): class y = coin (red, green), feature x = outcome (heads, tails). Conditioning = restrict to one row or
// column and divide by its sum.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, column, bars } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const ui = layout(el, {
    title: 'Prior, class conditional, joint, evidence, posterior -- read off a count table',
    caption: 'Rows: the class y (which coin), columns: the feature x (outcome of the flip). Choose a term and click a cell: ' +
      'the dark cell is the numerator, the light frame the set we divide by. "Bayes decision" marks the larger posterior in ' +
      'every column and counts the remaining errors. Right: the chosen term for all cells (green value: the selected cell).',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 290, xlim: [-0.2, 4], ylim: [-0.75, 3.7] });
  const tb = bars(column(ui.stage), { width: 300, height: 230, ylabel: '', format: (v) => fmt(v, 3) });
  const TERMS = [['joint', 'joint p(x, y)'], ['evidence', 'evidence p(x)'], ['prior', 'prior p(y)'], ['cc', 'class conditional p(x|y)'], ['post', 'posterior p(y|x)'], ['dec', 'Bayes decision']];
  const term = sel(ui.controls, 'term', TERMS, 'post', draw);
  const n = [[17, 15], [1, 18]];                              // [red, green] x [heads, tails] (slide)
  const sl = [['red, heads', 0, 0], ['red, tails', 0, 1], ['green, heads', 1, 0], ['green, tails', 1, 1]]
    .map(([lab, r, c]) => slider(ui.controls, lab, { min: 0, max: 40, step: 1, value: n[r][c], format: (v) => v.toFixed(0) }, (v) => { n[r][c] = v; draw(); }));
  button(ui.controls, 'Slide counts', () => { [[17, 15], [1, 18]].forEach((row, r) => row.forEach((v, c) => { n[r][c] = v; sl[2 * r + c].set(v); })); draw(); });
  let cr = 0, cc = 0;                                         // selected cell: row (coin), column (outcome)
  plot.onClick((x, y) => { const c = Math.floor(x - 1), r = Math.floor(3 - y); if (c >= 0 && c < 2 && r >= 0 && r < 2) { cr = r; cc = c; draw(); } });
  const ROW = ['red', 'green'], COL = ['heads', 'tails'], RCOL = [C.red, C.darkgreen];
  const rect = (c, r) => [[1 + c, 2 - r], [2 + c, 2 - r], [2 + c, 3 - r], [1 + c, 3 - r]];   // c, r in 0..2 (2 = sum)
  function draw() {
    const rs = n.map((row) => row[0] + row[1]), cs = [n[0][0] + n[1][0], n[0][1] + n[1][1]], N = rs[0] + rs[1] || 1;
    const val = (r, c) => (r === 2 && c === 2 ? N : r === 2 ? cs[c] : c === 2 ? rs[r] : n[r][c]);
    const t = term.get();
    // numerator cells and denominator cells of the chosen term
    let num = [], den = [];
    if (t === 'joint') { num = [[cr, cc]]; den = [[2, 2]]; }
    if (t === 'evidence') { num = [[2, cc]]; den = [[2, 2]]; }
    if (t === 'prior') { num = [[cr, 2]]; den = [[2, 2]]; }
    if (t === 'cc') { num = [[cr, cc]]; den = [[cr, 2]]; }
    if (t === 'post') { num = [[cr, cc]]; den = [[2, cc]]; }
    const dec = [0, 1].map((c) => (n[0][c] >= n[1][c] ? 0 : 1));   // Bayes decision per column (largest posterior)
    plot.clear();
    for (let r = 0; r <= 2; r++) for (let c = 0; c <= 2; c++) {
      const isNum = num.some(([a, b]) => a === r && b === c), isDen = den.some(([a, b]) => a === r && b === c);
      const isDec = t === 'dec' && r < 2 && c < 2 && dec[c] === r, isErr = t === 'dec' && r < 2 && c < 2 && dec[c] !== r;
      const fill = isNum ? C.base : isDen ? alpha(C.base, 0.2) : isDec ? alpha(C.green, 0.35) : isErr ? alpha(C.red, 0.15) : r === 2 || c === 2 ? '#f4f4f4' : '#fff';
      plot.line(rect(c, r), { color: isDen ? C.base : '#bbb', width: isDen ? 3 : 1, fill });
      plot.text(1.5 + c, 2.5 - r, String(val(r, c)), { align: 'center', size: 16, color: isNum ? '#fff' : C.black });
    }
    COL.concat('sum').forEach((s, c) => plot.text(1.5 + c, 3.3, s, { align: 'center', color: C.gray }));
    ROW.concat('sum').forEach((s, r) => plot.text(0.9, 2.5 - r, s, { align: 'right', color: r < 2 ? RCOL[r] : C.gray }));
    plot.text(0.1, 3.3, 'y \\ x', { color: C.gray, size: 11 });
    const f = (a, b) => `${a}/${b} = ${fmt(b ? a / b : 0, 3)}`, q = (a, b) => (b ? a / b : 0);
    const y = ROW[cr], x = COL[cc], H = ['H', 'T'], cells = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let txt, note = '', items;
    const sel = (r, c) => r === cr && c === cc;
    if (t === 'joint') {
      txt = `p(${x}, ${y}) = ${f(n[cr][cc], N)}  (one cell over all flips)`;
      items = cells.map(([r, c]) => ({ label: `${ROW[r]}, ${H[c]}`, value: n[r][c] / N, color: RCOL[r], highlight: sel(r, c) }));
    }
    if (t === 'evidence') {
      txt = `p(${x}) = ${f(cs[cc], N)}  (column sum: marginalize over the coin)`;
      items = [0, 1].map((c) => ({ label: `p(${COL[c]})`, value: cs[c] / N, color: C.gray, highlight: c === cc }));
    }
    if (t === 'prior') {
      txt = `p(${y}) = ${f(rs[cr], N)}  (row sum: marginalize over the outcome)`;
      items = [0, 1].map((r) => ({ label: `p(${ROW[r]})`, value: rs[r] / N, color: RCOL[r], highlight: r === cr }));
    }
    if (t === 'cc') {
      txt = `p(${x}|${y}) = ${f(n[cr][cc], rs[cr])}  (restrict to the ${y} row)`;
      items = cells.map(([r, c]) => ({ label: `p(${H[c]}|${ROW[r]})`, value: q(n[r][c], rs[r]), color: RCOL[r], highlight: sel(r, c) }));
    }
    if (t === 'post') {
      const bayes = cs[cc] ? (rs[cr] / N) * (rs[cr] ? n[cr][cc] / rs[cr] : 0) / (cs[cc] / N) : 0;
      txt = `p(${y}|${x}) = ${f(n[cr][cc], cs[cc])}  (restrict to the ${x} column)`;
      note = `Bayes rule: p(${y}) p(${x}|${y}) / p(${x}) = ${fmt(bayes, 3)}`;
      items = cells.map(([r, c]) => ({ label: `p(${ROW[r]}|${H[c]})`, value: q(n[r][c], cs[c]), color: RCOL[r], highlight: sel(r, c) }));
    }
    if (t === 'dec') {
      const err = n[1 - dec[0]][0] + n[1 - dec[1]][1];
      txt = `heads → ${ROW[dec[0]]}, tails → ${ROW[dec[1]]}: ${err}/${N} = ${fmt(100 * err / N, 3)} % errors`;
      note = 'red cells: errors -- no rule based on x alone does better';
      items = [0, 1].map((c) => ({ label: COL[c], sub: '→ ' + ROW[dec[c]], parts: [[n[dec[c]][c], C.green], [n[1 - dec[c]][c], C.red]] }));
    }
    if (note) plot.text(0.1, -0.4, note, { size: 12, color: t === 'post' ? C.blue : C.gray });
    tb.plot.ylabel = t === 'dec' ? 'flips (green: correct, red: errors)' : TERMS.find((e) => e[0] === t)[1];
    tb.update(items);
    ui.readout.textContent = txt;
  }
  draw();
}
