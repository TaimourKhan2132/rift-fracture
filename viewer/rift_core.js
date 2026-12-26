// RIFT without a screen: a hit in, pieces out. Runs in the browser and in node (check_viewer.py).
// Positions are in the object's unit box. The numbers must equal big_model.py and night_score.py.
(function (root) {
  const len = (x, y, z) => Math.sqrt(x * x + y * y + z * z);

  /** The cells still standing and the links between them. */
  function graph(o, alive) {
    const map = new Int32Array(o.cells).fill(-1), ids = [];
    for (let i = 0; i < o.cells; i++) if (!alive || alive[i]) { map[i] = ids.length; ids.push(i); }
    const u = [], v = [], area = [];
    for (let e = 0; e < o.u.length; e++) {
      if (map[o.u[e]] >= 0 && map[o.v[e]] >= 0) { u.push(map[o.u[e]]); v.push(map[o.v[e]]); area.push(o.area[e]); }
    }
    const xyz = new Float64Array(3 * ids.length), volume = new Float64Array(ids.length);
    ids.forEach((id, i) => { for (let k = 0; k < 3; k++) xyz[3 * i + k] = o.xyz[3 * id + k]; volume[i] = o.volume[id]; });
    return { n: ids.length, ids, u, v, area, xyz, volume, object: o, sigma: o.sigma };
  }

  function distances(g, hit) {
    const d = new Float64Array(g.n);
    for (let i = 0; i < g.n; i++) d[i] = len(g.xyz[3 * i] - hit[0], g.xyz[3 * i + 1] - hit[1], g.xyz[3 * i + 2] - hit[2]);
    return d;
  }
  const nearestFirst = d => Array.from(d.keys()).sort((a, b) => d[a] - d[b] || a - b);

  /** Groups of cells joined by unbroken links, largest volume first (0 = the part that stays). */
  function pieces(g, broken) {
    const parent = Int32Array.from({ length: g.n }, (_, i) => i);
    const find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
    for (let e = 0; e < g.u.length; e++) if (!broken[e]) {
      const a = find(g.u[e]), b = find(g.v[e]);
      parent[Math.max(a, b)] = Math.min(a, b);
    }
    const size = new Float64Array(g.n), roots = [];
    for (let i = 0; i < g.n; i++) { size[find(i)] += g.volume[i]; if (parent[i] === i) roots.push(i); }
    roots.sort((a, b) => size[b] - size[a] || a - b);
    const number = new Map(roots.map((r, k) => [r, k]));
    return Int32Array.from({ length: g.n }, (_, i) => number.get(find(i)));
  }

  /** Baseline B2: everything within a radius, split at half the radius. */
  function radiusRule(g, hit, strength) {
    const d = distances(g, hit), total = g.volume.reduce((a, b) => a + b, 0);
    let share = 0, best = strength, radius = -1;
    for (const i of nearestFirst(d)) {
      share += g.volume[i] / total;
      if (Math.abs(share - strength) < best) { best = Math.abs(share - strength); radius = d[i]; }
    }
    const zone = i => d[i] <= radius / 2 ? 2 : d[i] <= radius ? 1 : 0;
    return pieces(g, g.u.map((a, e) => zone(a) !== zone(g.v[e])));
  }

  /** impact_physics.py: (M + hK)^-1 once per state of the object, by Cholesky. */
  function spread(g) {
    const n = g.n, a = new Float64Array(n * n), h = 1 / 30;
    for (let i = 0; i < n; i++) a[i * n + i] = g.volume[i];
    for (let e = 0; e < g.u.length; e++) {
      const u = g.u[e], v = g.v[e];
      const w = h * g.area[e] / len(g.xyz[3 * u] - g.xyz[3 * v], g.xyz[3 * u + 1] - g.xyz[3 * v + 1], g.xyz[3 * u + 2] - g.xyz[3 * v + 2]);
      a[u * n + u] += w; a[v * n + v] += w; a[u * n + v] -= w; a[v * n + u] -= w;
    }
    for (let j = 0; j < n; j++) {
      for (let k = 0; k < j; k++) { const f = a[j * n + k]; if (f) for (let i = j; i < n; i++) a[i * n + j] -= a[i * n + k] * f; }
      const d = Math.sqrt(a[j * n + j]);
      for (let i = j; i < n; i++) a[i * n + j] /= d;
    }
    return load => {
      const x = Float64Array.from(load);
      for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= a[i * n + k] * x[k]; x[i] /= a[i * n + i]; }
      for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= a[k * n + i] * x[k]; x[i] /= a[i * n + i]; }
      return x;
    };
  }

  /** How far the push reaches every cell, the breaking threshold, and what the formula alone breaks. */
  function physics(g, hit, level) {
    g.solve = g.solve || spread(g);
    const o = g.object, per = o.samples.length / 3 / o.cells, load = new Float64Array(g.n);
    g.ids.forEach((id, i) => {
      let inside = 0;
      for (let k = id * per; k < (id + 1) * per; k++)
        if (len(o.samples[3 * k] - hit[0], o.samples[3 * k + 1] - hit[1], o.samples[3 * k + 2] - hit[2]) < .05) inside++;
      load[i] = g.volume[i] * inside / per;
    });
    const r = g.solve(load), sigma = g.sigma[level];
    const jump = g.u.map((u, e) => Math.abs(r[u] - r[g.v[e]]));
    const label = pieces(g, jump.map(j => j > sigma));
    return { r, sigma, jump, label };
  }

  /** The network's inputs for one hit. Same order as BigModel.inputs. */
  function features(g, hit, level, strength, usePhysics) {
    const n = g.n, l = g.u.length, total = g.volume.reduce((a, b) => a + b, 0), mean = total / n;
    const width = Math.cbrt(mean), power = strength / .12, d = distances(g, hit), rank = new Float64Array(3 * n);
    const meanArea = g.area.reduce((a, b) => a + b, 0) / l;
    let nearer = 0;
    for (const i of nearestFirst(d)) {
      const share = g.volume[i] / total, q = nearer + share / 2;
      nearer += share;
      const ratio = Math.min(3, Math.max(-3, Math.log(Math.max(q / strength, 1e-4))));
      rank.set([q, ratio / 3, 1 / (1 + Math.exp(4 * ratio))], 3 * i);
    }
    const touching = new Float64Array(n), degree = new Float64Array(n);
    for (let e = 0; e < l; e++) for (const i of [g.u[e], g.v[e]]) { touching[i] += g.area[e]; degree[i]++; }
    const p = usePhysics ? physics(g, hit, level) : null;
    const depth = x => Math.min(6, Math.max(-6, Math.log(Math.max(x / p.sigma, 1e-4)))) / 3;
    const top = p ? Math.max(...p.r, 1e-12) : 1;
    const C = p ? 12 : 9, G = p ? 14 : 11, cell = new Float32Array(n * C), link = new Float32Array(l * G);
    for (let i = 0; i < n; i++) {
      const row = [g.volume[i] / mean, d[i], d[i] / width / 10, power, rank[3 * i], rank[3 * i + 1], rank[3 * i + 2],
        touching[i] / Math.pow(g.volume[i], 2 / 3) / 5, degree[i] / 12];
      if (p) row.push(depth(p.r[i]), p.r[i] / top, p.label[i] ? 1 : 0);
      cell.set(row, i * C);
    }
    const adj = new Float32Array(n * n);
    for (let e = 0; e < l; e++) {
      const u = g.u[e], v = g.v[e], a = 3 * u, b = 3 * v;
      adj[u * n + v] = 1 / degree[u]; adj[v * n + u] = 1 / degree[v];
      const radius = len((g.xyz[a] + g.xyz[b]) / 2 - hit[0], (g.xyz[a + 1] + g.xyz[b + 1]) / 2 - hit[1], (g.xyz[a + 2] + g.xyz[b + 2]) / 2 - hit[2]);
      const row = [g.area[e] / meanArea, 10 * len(g.xyz[a] - g.xyz[b], g.xyz[a + 1] - g.xyz[b + 1], g.xyz[a + 2] - g.xyz[b + 2]),
        radius, radius / width, power];
      for (let k = 0; k < 3; k++) row.push((rank[a + k] + rank[b + k]) / 2);
      for (let k = 0; k < 3; k++) row.push(Math.abs(rank[a + k] - rank[b + k]));
      if (p) row.push(depth(p.jump[e]), p.jump[e] / Math.max(p.r[u] + p.r[v], 1e-12), (p.label[u] !== 0) !== (p.label[v] !== 0) ? 1 : 0);
      link.set(row, e * G);
    }
    return { cell, link, adj, n, l, C, G };
  }

  /** For every two cells: distance in cell widths (two forms), and whether they touch. */
  function pairs(g) {
    const n = g.n, out = new Float32Array(3 * n * n), width = Math.cbrt(g.volume.reduce((a, b) => a + b, 0) / n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const gap = len(g.xyz[3 * i] - g.xyz[3 * j], g.xyz[3 * i + 1] - g.xyz[3 * j + 1], g.xyz[3 * i + 2] - g.xyz[3 * j + 2]) / width;
      out[3 * (i * n + j)] = gap / 5; out[3 * (i * n + j) + 1] = Math.exp(-gap);
    }
    for (let e = 0; e < g.u.length; e++) out[3 * (g.u[e] * n + g.v[e]) + 2] = out[3 * (g.v[e] * n + g.u[e]) + 2] = 1;
    return out;
  }

  /** Two steps: draw the hole, then join the loose cells by their strongest average bond. */
  function decode(g, linkLogit, bodyLogit, how) {
    const odds = Array.from(linkLogit, x => x - Math.log(how.posWeight)), edge = Math.log(how.cut / (1 - how.cut));
    const loose = how.outline === "body" ? Array.from(bodyLogit, x => x > edge)
      : Array.from(pieces(g, odds.map(x => x > edge)), x => x !== 0);
    const group = Int32Array.from({ length: g.n }, (_, i) => i), bonds = new Map();
    const at = i => bonds.get(i) || bonds.set(i, new Map()).get(i);
    for (let e = 0; e < g.u.length; e++) if (loose[g.u[e]] && loose[g.v[e]]) {
      const bond = [-odds[e] * g.area[e], g.area[e]];
      at(g.u[e]).set(g.v[e], bond); at(g.v[e]).set(g.u[e], bond);
    }
    for (;;) {
      let best = how.join, a = -1, b = -1;
      for (const [i, near] of bonds) for (const [j, [s, w]] of near) if (i < j && s / w > best) { best = s / w; a = i; b = j; }
      if (a < 0) break;
      for (let i = 0; i < g.n; i++) if (group[i] === b) group[i] = a;
      const moved = bonds.get(b); bonds.delete(b); bonds.get(a).delete(b);
      for (const [c, bond] of moved) if (c !== a) {
        bonds.get(c).delete(b);
        const old = bonds.get(a).get(c);
        if (old) { old[0] += bond[0]; old[1] += bond[1]; } else { bonds.get(a).set(c, bond); bonds.get(c).set(a, bond); }
      }
    }
    return pieces(g, g.u.map((u, e) => loose[u] !== loose[g.v[e]] || (loose[u] && group[u] !== group[g.v[e]])));
  }

  /** Run a loaded ONNX model on one hit. `ort` is onnxruntime (web or node). */
  async function network(ort, model, how, g, hit, level, strength) {
    const f = features(g, hit, level, strength, how.physics), T = ort.Tensor;
    // How cells heed each other depends on the object only: keep it until the object changes.
    g.heed = g.heed || new Map();
    if (!g.heed.has(model)) g.heed.set(model, (await model.shape.run({ pairs: new T("float32", pairs(g), [f.n, f.n, 3]) })).heed);
    const ends = a => new T("int64", BigInt64Array.from(a, BigInt), [f.l]);
    const out = await model.hit.run({
      cells: new T("float32", f.cell, [f.n, f.C]), links: new T("float32", f.link, [f.l, f.G]),
      heed: g.heed.get(model), adjacency: new T("float32", f.adj, [f.n, f.n]), u: ends(g.u), v: ends(g.v)
    });
    return { label: decode(g, out.link.data, out.body.data, how), link: out.link.data, body: out.body.data, inputs: f };
  }

  root.Rift = { graph, pieces, radiusRule, physics, features, decode, network };
  if (typeof module !== "undefined") module.exports = root.Rift;
})(typeof window === "undefined" ? globalThis : window);
