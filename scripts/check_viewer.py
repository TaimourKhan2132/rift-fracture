"""Run the viewer's JavaScript in node on recorded hits and compare it with Python.

    python scripts/check_viewer.py outputs/night/p1_28k/model.pt --modules <folder with node_modules>

Without physics inputs the network's answers must be equal. With them, the viewer measures the hit
on 64 sample points per cell instead of thousands of voxels, so only close agreement is expected.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from audit_v2 import ROOT
from big_model import load
from fracture_metrics import fragments, scores
from impact_physics import shape_physics
from night_score import group_loose, outline
from ship_model import VIEWER, ship
from validate_rules import radius_groups

SCRIPT = r"""
const fs = require("fs"), path = require("path");
const [modules, folder, model] = process.argv.slice(-3);
const ort = require(path.join(modules, "onnxruntime-web")), R = require(path.join(folder, "../../viewer/rift_core.js"));
ort.env.wasm.numThreads = 1; ort.env.logLevel = "error";
global.window = {}; eval(fs.readFileSync(path.join(folder, "objects.js"), "utf8"));
const bytes = (s, T) => new T(Uint8Array.from(Buffer.from(s, "base64")).buffer);
(async () => {
  const how = JSON.parse(fs.readFileSync(path.join(folder, "models", model + ".rift")));
  const read = s => ort.InferenceSession.create(Buffer.from(s, "base64")), net = { shape: await read(how.shape), hit: await read(how.hit) };
  const out = []; let ms = 0, count = 0;
  for (const o of window.RIFT_OBJECTS) {
    for (const k of ["xyz", "volume", "area", "samples", "hits"]) o[k] = bytes(o[k], Float32Array);
    const g = R.graph(o);
    for (let h = 0; h < 50; h += 7) for (let s = 0; s < 6; s++) {
      const hit = o.hits.slice(3 * h, 3 * h + 3), t = performance.now();
      const a = await R.network(ort, net, how, g, hit, s, o.strength[s]);
      if (h) { ms += performance.now() - t; count++; }
      out.push({ id: o.id, h, s, link: Array.from(a.link), body: Array.from(a.body), label: Array.from(a.label),
                 rule: Array.from(R.radiusRule(g, hit, o.strength[s])), physics: Array.from(R.physics(g, hit, s).label) });
    }
  }
  fs.writeFileSync(path.join(folder, "check.json"), JSON.stringify({ ms: ms / count, out }));
})();
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--modules", type=Path, required=True)
    args = parser.parse_args()
    _, how = ship(args.model)
    subprocess.run(["node", "-e", SCRIPT, "--"] +
                   [str(args.modules.resolve()), str(VIEWER.resolve()), how["name"]], check=True)
    answer = json.loads((VIEWER / "check.json").read_text())
    (VIEWER / "check.json").unlink()
    model, cache, worst, same, rule, agree, physics = load(args.model), {}, 0., 0, 0, [], []
    for r in answer["out"]:
        i = r["id"]
        if i not in cache:
            path = ROOT / f"data/rift-arch/samples_v2/{i:05d}.npz"
            with np.load(path) as d:
                cache[i] = {k: d[k] for k in ("cell_centroid", "cell_volume", "links", "link_area", "hit_point", "strength")}
            cache[i]["physics"] = shape_physics(path, "cpu")
        c = cache[i]
        links, vol, area = c["links"].astype(int), c["cell_volume"].astype(float), c["link_area"].astype(float)
        u, v = links.T
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
        adj = np.zeros((256, 256), np.float32)
        adj[u, v] = adj[v, u] = 1
        touching = np.bincount(links.ravel(), np.repeat(area, 2), 256)
        rr, sigma, loose = c["physics"]
        row = 6 * r["h"] + r["s"]
        g = dict(xyz=t(c["cell_centroid"]), volume=t(vol), links=torch.as_tensor(links)[None], area=t(area),
                 area_mean=t(area.mean()), adj=t(adj / adj.sum(1, keepdims=True)),
                 geo=t(np.stack((touching / vol ** (2 / 3) / 5, adj.sum(1) / 12), -1)),
                 r=rr[None, r["h"]][None], sigma=sigma[None, r["s"]][None], loose=loose[None, row][None])
        with torch.no_grad():
            out = model(g, t(c["hit_point"][r["h"]])[None], t(c["strength"][r["s"]])[None])
        link, body = out["link"][0, 0].numpy(), out["body"][0, 0].numpy()
        worst = max(worst, np.abs(link - r["link"]).max())
        odds = link - np.log(how["posWeight"])
        hole = outline(how["outline"], how["cut"], links, odds[None], body[None], vol)[0]
        want = fragments(links, group_loose(links, hole, -odds, area, [how["join"]])[0][None], vol)
        same += np.array_equal(want[0], r["label"])
        agree.append(scores(want, np.array([r["label"]]), links, vol)["ari"][0])
        zone = radius_groups(c["cell_centroid"], vol, c["hit_point"], c["strength"])[row]
        rule += np.array_equal(fragments(links, (zone[u] != zone[v])[None], vol)[0], r["rule"])
        physics.append(np.mean((np.array(r["physics"]) != 0) == loose[row].numpy()))
    n = len(answer["out"])
    print(f"{n} hits: same pieces {same}, average agreement (ARI) {np.mean(agree):.4f}, largest logit difference {worst:.1e}, "
          f"same radius rule {rule}, physics cells equal {np.mean(physics):.4f}, {answer['ms']:.1f} ms per hit in JavaScript")
    if rule < n or (not how["physics"] and (same < n or worst > .02)) or np.mean(agree) < .95:
        raise SystemExit("the viewer and Python disagree")


if __name__ == "__main__":
    main()
