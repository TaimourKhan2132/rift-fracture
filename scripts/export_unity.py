"""Pack objects for the Unity demo: 256 exact pieces per object, as one JSON each.

    python scripts/export_unity.py --ids 12,20,28,43,59,103 --unity C:\\...\\RIFT-K1

Without --unity the files go to outputs/unity/. Models are sent separately by ship_model.py.
Needs manifold3d (cell_meshes.py). Only training and validation shapes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_v2 import DATA, ROOT
from cell_meshes import cell_meshes
from impact_physics import shape_physics
from validate_rules import verified_ids


def sample_points(s, per_cell=64, seed=0):
    """Random points inside every cell, in the unit box: used to see which cells a hit touches."""
    rng, grid = np.random.default_rng(seed), s["cell_grid"]
    index = np.argwhere(grid >= 0)
    cell = grid[tuple(index.T)]
    return np.concatenate([s["voxel_origin"] + (rng.choice(index[cell == c], per_cell) + rng.random((per_cell, 3))) *
                           float(s["voxel_spacing"]) for c in range(len(s["cell_volume"]))])


def export_object(shape_id, path):
    """Unity is left-handed, so z is mirrored and triangles are reversed."""
    pieces, s = cell_meshes(shape_id)
    scale, offset = float(s["to_metres_scale"]), s["to_metres_offset"]
    low = min(v[:, 1].min() for v, _ in pieces)
    vertices, vertex_start = [], [0]
    for v, f in pieces:
        corners = ((v - [0, low, 0]) * [1, 1, -1])[f[:, ::-1]].reshape(-1, 3)     # flat shading: no shared corners
        vertices.append(corners)
        vertex_start.append(vertex_start[-1] + len(corners))
    _, sigma, _ = shape_physics(DATA / "samples_v2" / f"{shape_id:05d}.npz", "cpu")
    flat = lambda x, digits=5: [round(float(q), digits) for q in np.asarray(x).ravel()]
    data = dict(id=shape_id, cells=len(pieces), scale=scale, offset=flat([offset[0], offset[1] - low, -offset[2]]),
                xyz=flat(s["cell_centroid"], 7), volume=flat(s["cell_volume"], 10),
                u=s["links"][:, 0].tolist(), v=s["links"][:, 1].tolist(), area=flat(s["link_area"], 9),
                samples=flat(sample_points(s), 5), sigma=[float(x) for x in sigma],
                vertexStart=vertex_start, vertices=flat(np.concatenate(vertices)))
    path.write_text(json.dumps(data, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", default="12,20,28,43,59,103")
    parser.add_argument("--unity", type=Path)
    args = parser.parse_args()
    ids = list(map(int, args.ids.split(",")))
    split = verified_ids("train", "validation")
    if set(ids) - set(split["train"]) - set(split["validation"]):
        raise SystemExit("arches and beams are sealed")
    out = args.unity / "Assets/RiftDemo/Generated" if args.unity else ROOT / "outputs/unity/RiftDemo/Generated"
    out.mkdir(parents=True, exist_ok=True)
    for i in ids:
        export_object(i, out / f"object_{i:05d}.json")
        print(out / f"object_{i:05d}.json")


if __name__ == "__main__":
    main()
