"""Pick typical impacts and save the teacher's, the radius rule's and RIFT's pieces for render_breaks.py.

To avoid showing only lucky hits, each picked hit is the one whose RIFT score (ARI) is closest to
RIFT's own average on that object, among hits where the teacher breaks something off.
    python scripts/compare_breaks.py outputs/night/h_wall_physics --ids 12,28,20
"""
import argparse
from pathlib import Path

import numpy as np

from audit_v2 import DATA, ROOT
from big_model import load
from fracture_metrics import scores
from final_score import Shape
from night_train import Data

OUT = ROOT / "outputs/visuals"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--level", type=int, default=5, help="strength index 0-5 (5 = 12%%)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data, model = Data("cpu"), load(args.model / "model.pt")
    for shape_id in map(int, args.ids.split(",")):
        k = int(np.flatnonzero(data.ids == shape_id)[0])
        if data.is_train[k] and data.family[k] != model.cfg["holdout"]:
            raise SystemExit(f"shape {shape_id} was in this model's training set")
        with np.load(DATA / "samples_v2" / f"{shape_id:05d}.npz") as d:
            s = {key: d[key] for key in d.files}
        shape = Shape(data, k)
        links, volume, truth = shape.links, shape.volume, shape.labels
        rule, rift = shape.rule(), shape.model(model)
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
