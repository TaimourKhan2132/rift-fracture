"""How well does the teacher agree with itself? The real ceiling for any model.

    python scripts/night_cpu.py --until 11:30          (rift-teacher)

Takes a shape, covers the SAME surface with different triangles, runs fracture-modes again, and
labels the SAME cells with the SAME 50 hits. Two teachers, one shape: where they disagree, the
label depends on the mesh and not on the shape, and no network can learn it from the shape.

Variant 0 keeps the original triangles. It must reproduce the stored labels exactly, which checks
this script. Variants 1, 2 ... use other triangle sizes. The settings of dataset v2 are unchanged.
Outputs: outputs/night/teacher_twice/<id>_v<variant>.npz with cell_fragment (50, 6, 256).
Only training and validation shapes: arches and beams stay sealed.
"""
import argparse
import json
import multiprocessing
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui
from cell_graph import locate_in_tets
from make_dataset import (CALIBRATION_HITS, TEACHER, calibrate, hit_distances, label_hit, sub_seed)
from teacher import build_teacher, load_shape, piece_volumes, sample_impacts, tet_pieces

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT.parent / "rift-fracture"               # the full shapes and fracture-modes live there
OUT = ROOT / "outputs/night/teacher_twice"
# Triangle sizes of the variants. Dataset v2 used 0.015.
EDGES = {1: .0165, 2: .0138, 3: .0182, 4: .0144, 5: .0157, 6: .0173, 7: .0133, 8: .0161, 9: .0190, 10: .0147}
# Teachers with other settings, each run on two different meshes: does a finer teacher repeat itself better?
# 1xx: twice the cage. 2xx: twice the modes. 4xx: four times the modes. The last digits pick the triangle size.
FINER = {1: dict(cage=10000), 2: dict(modes=40), 4: dict(modes=80)}


def remesh(v, f, edge):
    import gpytoolbox
    u, g = gpytoolbox.remesh_botsch(v, f.astype(np.int32), i=10, h=edge, project=True)
    return np.asarray(u), np.asarray(g, dtype=np.int32)


def one(job):
    shape_id, variant = job
    path = OUT / f"{shape_id:05d}_v{variant}.npz"
    started = time.time()
    try:
        with np.load(ROOT / "data/rift-arch/samples_v2" / f"{shape_id:05d}.npz") as d:
            s = {k: d[k] for k in d.files}
        v, f = load_shape(SOURCE / f"data/rift-arch/shapes/{shape_id:05d}.obj")
        setting = dict(TEACHER, **FINER.get(variant // 100, {}))
        w, g = (v, f) if variant % 100 == 0 else remesh(v, f, EDGES[variant % 100])
        T = build_teacher(w, g, setting["cage"], setting["d"], setting["modes"], setting["grid_size"],
                          setting["minratio"], SOURCE / "third_party/fracture-modes", display_mesh=False)
        fm = T["fm"]
        index = np.argwhere(s["cell_grid"] >= 0)
        cell = s["cell_grid"][tuple(index.T)].astype(np.int64)
        vox = s["voxel_origin"] + (index + .5) * float(s["voxel_spacing"])
        cell_vol = np.bincount(cell) * float(s["voxel_spacing"]) ** 3
        voxel_tet, missed = locate_in_tets(vox, T["nodes"], T["elements"])
        voxel_piece = tet_pieces(fm)[voxel_tet]
        # Calibration hits and labelled hits are drawn on the original surface, as in the dataset.
        points, directions = sample_impacts(v, f, CALIBRATION_HITS, sub_seed(shape_id, 2))
        cal = [hit_distances(fm, p, d, TEACHER["d"], "mass") for p, d in zip(points, directions)]
        points, directions = sample_impacts(v, f, 50, sub_seed(shape_id, 1))
        hits = [hit_distances(fm, p, d, TEACHER["d"], "mass") for p, d in zip(points, directions)]
        thresholds, _ = calibrate(fm, cal, piece_volumes(T))
        links = s["links"].astype(np.int64)
        labels = np.stack([np.stack([label_hit(fm, d, t, voxel_piece, cell, links, cell_vol)["cell_fragment"]
                                     for t in thresholds]) for d in hits])
        same = float(np.mean(labels == s["cell_fragment"]))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, cell_fragment=labels, thresholds=np.array(thresholds), triangles=len(g),
                            pieces=fm.precomputed_num_pieces, original_pieces_missed=missed)
        tmp.replace(path)
        return shape_id, variant, f"{time.time() - started:.0f} s, {len(g)} triangles, identical cell labels {same:.3f}"
    except Exception:
        (OUT / f"{shape_id:05d}_v{variant}.error.txt").write_text(traceback.format_exc())
        return shape_id, variant, "FAILED, see the error file"


def job_list():
    split = json.loads((ROOT / "data/rift-arch/splits/v2-family-v1.json").read_text())["ids"]
    family = {}
    for line in (ROOT / "data/rift-arch/shapes.jsonl").read_text().splitlines():
        r = json.loads(line)
        family[r["id"]] = r["family"]
    allowed = split["train"] + split["validation"]
    group = lambda name: [i for i in allowed if family[i] == name]
    pick = {n: group(n)[::step] for n, step in
            (("slab", 3), ("wall", 12), ("l_corner", 12), ("pillar_square", 12), ("pillar_round", 12))}
    # x00 keeps the original triangles: 40-mode labels for training shapes, on their own cells and hits.
    order = ("wall", "l_corner", "wall", "pillar_square", "wall", "l_corner", "pillar_round")
    left = {n: iter(group(n)[5::12]) for n in set(order)}
    pilot = [(next(left[n]), 200) for _ in range(8) for n in order]
    self_check = [(pick["slab"][0], 0), (pick["wall"][0], 0)]
    # Many variants of few shapes: what would the best possible model score, and does a vote help?
    slabs = [(i, v) for v in range(1, 5) for i in pick["slab"][:16]]
    finer = [(i, 100 * k + v) for k in (1, 2, 4) for v in (1, 2) for i in pick["slab"][:8]]
    # The other families: does the teacher with more modes repeat itself better there too?
    others = [(i, m + v) for n in ("wall", "l_corner", "pillar_square", "pillar_round") for i in pick[n][:3]
              for m in (0, 200) for v in (1, 2)]
    more = [(i, v) for v in range(5, 9) for i in pick["slab"][:16]]
    # Then one more opinion on many shapes.
    wide = [(i, 1) for i in pick["slab"]]
    return self_check + slabs + finer + others + pilot + more + wide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", default="11:30")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    def late():
        now = datetime.now()
        return (now.hour < 18 and f"{now:%H:%M}" >= args.until) or (OUT.parent / "STOP").exists() \
            or (OUT.parent / "STOP_CPU").exists()
    todo = [j for j in job_list() if not (OUT / f"{j[0]:05d}_v{j[1]}.npz").exists()
            and not (OUT / f"{j[0]:05d}_v{j[1]}.error.txt").exists()]
    with ui.Run("RIFT teacher against itself", OUT, steps=1) as run, run.step(f"{len(todo)} teacher runs"):
        with multiprocessing.Pool(args.workers, maxtasksperchild=1) as pool:
            waiting, queue = [], iter(todo)
            while True:
                while len(waiting) < args.workers and not late():
                    job = next(queue, None)
                    if job is None:
                        break
                    waiting.append(pool.apply_async(one, (job,)))
                if not waiting:
                    break
                for r in [r for r in waiting if r.ready()]:
                    waiting.remove(r)
                    print("shape %d variant %d: %s" % r.get(), flush=True)
                time.sleep(2)
    go = OUT.parent / "GO_CPU"                                   # all done: let the window wait again
    if go.exists():
        go.unlink()


if __name__ == "__main__":
    main()
