"""Pick typical impacts and save the teacher's, the radius rule's and RIFT's pieces for render_breaks.py.

To avoid showing only lucky hits, each picked hit is the one whose RIFT score (ARI) is closest to
RIFT's own average on that object, among hits where the teacher breaks something off.
    python scripts/compare_breaks.py outputs/night/h_wall_b06 --ids 12,28,20 --outline body --cut .35 --join .5
"""
import argparse
from pathlib import Path

import numpy as np

from audit_v2 import DATA, ROOT
from fracture_metrics import fragments, scores
from night_score import group_loose, load_model, outline, outputs
from night_train import Data
from validate_rules import radius_groups

OUT = ROOT / "outputs/visuals"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--outline", choices=("body", "link"), required=True)
    parser.add_argument("--cut", type=float, required=True)
    parser.add_argument("--join", type=float, required=True)
    parser.add_argument("--level", type=int, default=5, help="strength index 0-5 (5 = 12%%)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data, model = Data("cpu"), load_model(args.model)
    for shape_id in map(int, args.ids.split(",")):
        k = int(np.flatnonzero(data.ids == shape_id)[0])
        if data.is_train[k] and data.family[k] != model.cfg["holdout"]:
            raise SystemExit(f"shape {shape_id} was in this model's training set")
        with np.load(DATA / "samples_v2" / f"{shape_id:05d}.npz") as d:
            s = {key: d[key] for key in d.files}
        links, volume, area = s["links"].astype(int), s["cell_volume"].astype(float), s["link_area"].astype(float)
        u, v = links.T
        truth = s["cell_fragment"].reshape(300, -1).astype(np.int64)
        zone = radius_groups(s["cell_centroid"], volume, s["hit_point"], s["strength"])
        rule = fragments(links, zone[:, u] != zone[:, v], volume)
        link, body = outputs([model], data, k)
        loose = outline(args.outline, args.cut, links, link, body, volume)
        rift = fragments(links, np.stack([group_loose(links, loose[c], -link[c], area, [args.join])[0]
                                          for c in range(300)]), volume)
        rows = np.arange(50) * 6 + args.level
        ours = scores(truth, rift, links, volume)["ari"][rows]
        theirs = scores(truth, rule, links, volume)["ari"][rows]
        counts = truth[rows].max(1)
        usable = np.flatnonzero(counts > 0)
        h = int(usable[np.abs(ours[usable] - ours.mean()).argmin()])
        row = rows[h]
        scale = float(s["to_metres_scale"])
        path = OUT / f"{shape_id:05d}_h{h:02d}_s{args.level}.npz"
        np.savez(path, shape_id=shape_id, hit_m=s["hit_point"][h] * scale + s["to_metres_offset"],
                 hit_normal=s["hit_normal"][h], volume_m3=volume * scale**3,
                 teacher=truth[row], rule=rule[row], rift=rift[row])
        print(f"{path.name}: hit {h}, ARI RIFT {ours[h]:.2f} (average {ours.mean():.2f}), rule {theirs[h]:.2f} "
              f"(average {theirs.mean():.2f}); loose pieces teacher {truth[row].max()}, RIFT {rift[row].max()}, rule {rule[row].max()}")


if __name__ == "__main__":
    main()
