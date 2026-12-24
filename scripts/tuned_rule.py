"""How good can the radius rule get? Tune its size and inner split on training families, then score slabs.

The published B2 breaks off exactly the requested share and splits the hole at half the radius. Here
both numbers are free: `size` multiplies the requested share, `inner` places the split (0 = no split).
    python scripts/tuned_rule.py
"""
import json

import numpy as np

import ui
from audit_v2 import ROOT
from fracture_metrics import fragments, scores
from night_score import KEYS, means
from night_train import Data
from validate_rules import radius_groups

SIZES, INNER = (.4, .55, .7, .85, 1., 1.2), (0., .5, .7)


def sums(data, which, options, run, name):
    table = {o: [] for o in options}
    for k in run.track(which, name):
        n = int(data.mask[k].sum())
        links, volume = data.links[k, :n].numpy(), data.volume[k].numpy().astype(float)
        xyz, hits = data.xyz[k].numpy(), data.hits[k].numpy()
        truth = data.frag[k].numpy().astype(np.int64)
        distance = np.linalg.norm(hits[:, None] - xyz, axis=2).repeat(6, axis=0)
        for size, inner in options:
            loose = radius_groups(xyz, volume, hits, data.strength[k].numpy() * size) > 0
            radius = np.where(loose, distance, -1).max(axis=1, keepdims=True)
            zone = loose * 1 + (loose & (distance <= inner * radius))
            pred = fragments(links, zone[:, links[:, 0]] != zone[:, links[:, 1]], volume)
            s = scores(truth, pred, links, volume)
            s["pieces"] = pred.max(axis=1) + 1
            table[size, inner].append([float(s[key].sum()) for key in KEYS])
    return {o: means(np.array(t)) for o, t in table.items()}


def main():
    out = ROOT / "outputs/tuned_rule"
    out.mkdir(parents=True, exist_ok=True)
    with ui.Run("RIFT tuned radius rule", out, steps=2) as run:
        data = Data("cpu")
        options = [(s, i) for s in SIZES for i in INNER]
        with run.step("Tune on every 10th shape of the four training families"):
            parts = [sums(data, np.flatnonzero(data.is_train & (data.family == f))[::10], options, run, f)
                     for f in ("wall", "l_corner", "pillar_square", "pillar_round")]
        average = {o: {q: float(np.mean([p[o][q] for p in parts])) for q in parts[0][o]} for o in options}
        best = max(options, key=lambda o: average[o]["ari"])
        with run.step("Score slabs with the published and the tuned rule"):
            slab = sums(data, np.flatnonzero(~data.is_train), list(dict.fromkeys([(1., .5), best])), run, "Slabs")
        columns = ["Where", "Size", "Inner", "ARI", "IoU", "F1", "Count MAE", "Pieces"]
        rows = [[where, str(o[0]), str(o[1])] + [f"{m[q]:.4f}" for q in ("ari", "iou", "f1", "count_mae", "pieces")]
                for where, group in (("training families", average), ("slabs", slab)) for o, m in group.items()]
        run.table("Radius rule", columns, rows)
        run.note(f"Best on training families: size {best[0]}, inner {best[1]}")
        run.log_markdown("\n".join("| " + " | ".join(r) + " |" for r in [columns, ["---"] * 8] + rows))
        (out / "summary.json").write_text(json.dumps(dict(best=best, slab=[[*k, v] for k, v in slab.items()]), indent=1))


if __name__ == "__main__":
    main()
