"""Pack a few objects for the viewer page: exact pieces, cells, and the teacher's recorded answers.

    python scripts/viewer_objects.py --ids 28,12,20,3,59,10,6,29

Writes outputs/viewer/objects.js. Needs manifold3d (cell_meshes.py). Only training and validation shapes.
"""
import argparse
import base64
import json

import numpy as np
import torch

from audit_v2 import DATA, ROOT
from cell_meshes import cell_meshes
from export_unity import sample_points
from impact_physics import shape_physics
from validate_rules import verified_ids


def pack(array, kind):
    return base64.b64encode(np.ascontiguousarray(array, kind).tobytes()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="28,12,20,3,59,10,6,29")
    ids = list(map(int, parser.parse_args().ids.split(",")))
    split = verified_ids("train", "validation")
    if set(ids) - set(split["train"]) - set(split["validation"]):
        raise SystemExit("arches and beams are sealed")
    about = {r["id"]: r for r in map(json.loads, (DATA / "shapes.jsonl").read_text().splitlines())}
    out = []
    for i in ids:
        pieces, s = cell_meshes(i)
        scale, offset = float(s["to_metres_scale"]), s["to_metres_offset"]
        low = min(v[:, 1].min() for v, _ in pieces)
        _, sigma, _ = shape_physics(DATA / "samples_v2" / f"{i:05d}.npz", "cpu")
        verts, faces, starts, first = [], [], [0], [0]
        for v, f in pieces:
            verts.append(v - [0, low, 0]); faces.append(f)
            starts.append(starts[-1] + len(v)); first.append(first[-1] + 3 * len(f))
        out.append(dict(
            id=i, family=about[i]["family"], text=about[i]["describe"], cells=256, scale=scale,
            offset=[float(offset[0]), float(offset[1] - low), float(offset[2])],
            vertices=pack(np.concatenate(verts), "f4"), faces=pack(np.concatenate(faces), "u2"),
            vertexStart=starts, faceStart=first, xyz=pack(s["cell_centroid"], "f4"), volume=pack(s["cell_volume"], "f4"),
            u=s["links"][:, 0].tolist(), v=s["links"][:, 1].tolist(), area=pack(s["link_area"], "f4"),
            samples=pack(sample_points(s), "f4"), sigma=[float(x) for x in sigma], hits=pack(s["hit_point"], "f4"),
            strength=[round(float(x), 3) for x in s["strength"]], truth=pack(s["cell_fragment"], "u1")))
        print(f"{i:05d} {about[i]['family']}: {len(out[-1]['vertices']) // 1000} kB of vertices")
    target = ROOT / "outputs/viewer/objects.js"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("window.RIFT_OBJECTS = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
