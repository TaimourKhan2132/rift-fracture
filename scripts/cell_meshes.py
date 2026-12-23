"""Turn a dataset sample into 256 solid, watertight pieces that can be drawn or simulated.

The dataset stores its cells as voxels, which look like stairs. This rebuilds each Voronoi
cell exactly: start from the whole shape and slice away everything nearer to another seed.
Coordinates are metres. Needs manifold3d (pip install manifold3d), used here and nowhere else.

    python scripts/cell_meshes.py --ids 103        check the pieces against the stored volumes
"""
import argparse

import numpy as np
from manifold3d import Manifold, Mesh
from scipy.spatial import cKDTree

from audit_v2 import DATA


def read_obj(path):
    v, f = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(v), np.array(f)


def cell_meshes(shape_id, neighbours=60):
    """Returns (list of (vertices, triangles) in metres, sample arrays)."""
    with np.load(DATA / "samples_v2" / f"{shape_id:05d}.npz", allow_pickle=False) as d:
        sample = {k: d[k] for k in d.files}
    v, f = read_obj(DATA / "shapes" / f"{shape_id:05d}.obj")
    scale, offset = float(sample["to_metres_scale"]), sample["to_metres_offset"]
    solid = Manifold(Mesh(((v - offset) / scale).astype(np.float32), f.astype(np.uint32)))
    # The mesh has thousands of small triangles on flat faces. Merging them only removes
    # points that lie within 0.0005 of the surface (the voxels were 0.0075 wide).
    solid = solid.simplify(5e-4)
    seeds = sample["cell_seed"].astype(float)
    near = cKDTree(seeds).query(seeds, k=min(neighbours, len(seeds)))[1]
    pieces = []
    for i, seed in enumerate(seeds):
        piece = solid
        for j in near[i][1:]:
            normal = seed - seeds[j]
            length = np.linalg.norm(normal)
            normal = normal / length
            # Keep the side of the halfway plane that is nearer to this seed.
            piece = piece.trim_by_plane(tuple(normal), float(normal @ (seed + seeds[j]) / 2))
        m = piece.to_mesh()
        pieces.append((np.asarray(m.vert_properties)[:, :3] * scale + offset, np.asarray(m.tri_verts)))
    return pieces, sample


def volume(v, f):
    return float(np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="103")
    for i in map(int, parser.parse_args().ids.split(",")):
        pieces, s = cell_meshes(i)
        got = np.array([volume(*p) for p in pieces])
        want = s["cell_volume"] * float(s["to_metres_scale"]) ** 3
        print(f"{i:05d}: {len(pieces)} pieces, {sum(len(f) for _, f in pieces)} triangles, total volume "
              f"{got.sum() / want.sum():.3f} of the voxel volume, median cell error "
              f"{np.median(np.abs(got - want) / want):.1%}, worst {np.max(np.abs(got - want) / want):.1%}")


if __name__ == "__main__":
    main()
