function predict(m, text) {
  const counts = {};
  for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const w = ` ${word} `;
    for (let n = 3; n <= 5; n++) {
      for (let i = 0; i === 0 || i + n <= w.length; i++) {
        const j = m.vocab[w.slice(i, i + n)];
        if (j !== undefined) counts[j] = (counts[j] || 0) + 1;
      }
      if (w.length <= n) break;
    }
  }
  const x = Object.entries(counts).map(([j, c]) => [j, c * m.idf[j]]);
  const norm = Math.hypot(...x.map(p => p[1])) || 1;
  const z = m.coef.map((row, k) => x.reduce((s, [j, v]) => s + row[j] * v / norm, m.bias[k]));
  const total = z.reduce((s, v) => s + Math.exp(v), 0);
  return m.classes.map((c, k) => [c, Math.exp(z[k]) / total]).sort((a, b) => b[1] - a[1]);
}
