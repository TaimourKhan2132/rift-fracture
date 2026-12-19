"""Verify the complete RIFT-Arch v2 release and generate family split v1."""
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

import ui
from fracture_metrics import fragments

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rift-arch"
OUT = ROOT / "outputs/audit_v2"
SPLIT = DATA / "splits/v2-family-v1.json"
FINGERPRINT = "8e98cc2cca90be1437304ad150df48582df9669a442484205a4fc5335a9c43c8"
FAMILIES = {
    "train": ("wall", "l_corner", "pillar_square", "pillar_round"),
    "validation": ("slab",),
    "test": ("arch", "beam"),
}
COUNTS = dict(wall=500, l_corner=300, arch=300, slab=300, beam=200,
              pillar_square=200, pillar_round=200)
SETTINGS = dict(dataset_version=2, data_seed=2027, push="mass", strength_stat="mean",
                strengths=[.02, .04, .06, .08, .10, .12], hits=50, calibration_hits=100,
                cells=256, lloyd_rounds=5, voxel=.0075, max_voxels=800000,
                teacher=dict(cage=5000, modes=20, d=1, grid_size=256, minratio=1.5))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def split_ids(shapes):
    require(Counter(s["family"] for s in shapes) == COUNTS, "wrong family counts")
    require(sorted(s["id"] for s in shapes) == list(range(2000)), "missing or repeated ID")
    require(len({s["md5"] for s in shapes}) == len(shapes), "duplicate OBJ content")
    require(Counter(f for group in FAMILIES.values() for f in group) ==
            Counter(COUNTS.keys()), "every family must occur exactly once")
    return {part: sorted(s["id"] for s in shapes if s["family"] in families)
            for part, families in FAMILIES.items()}


def checked_arrays(d, n):
    specs = dict(cell_centroid=(256, 3), cell_volume=(256,), hit_point=(50, 3),
                 strength=(6,), threshold=(6,), links=(n, 2), link_area=(n,), cell_fragment=(50, 6, 256),
                 link_broken=(50, 6, n), cell_fragments=(50, 6), broken_off=(50, 6))
    a = {key: d[key] for key in specs}
    for key, shape in specs.items():
        require(a[key].shape == shape and np.isfinite(a[key]).all(), f"invalid {key}")
    require(np.array_equal(a["strength"], np.float32(SETTINGS["strengths"])), "strength")
    require((np.diff(a["threshold"]) < 0).all(), "collapsed or reversed thresholds")
    volume, links = a["cell_volume"], a["links"]
    require((volume > 0).all() and (a["link_area"] > 0).all(), "nonpositive geometry")
    require(links.dtype.kind in "iu" and links.min() >= 0 and links.max() < 256, "link index")
    u, v = links.T
    require((u < v).all() and len(np.unique(u.astype(int)*256 + v)) == n, "duplicate/reversed link")
    labels, broken = a["cell_fragment"], a["link_broken"]
    require(labels.dtype.kind in "iu" and labels.min() >= 0 and labels.max() < 256, "fragment ID")
    require(broken.dtype == bool and np.array_equal(labels[:, :, u] != labels[:, :, v], broken),
            "link / fragment mismatch")
    require(np.array_equal(labels.max(axis=2) + 1, a["cell_fragments"]), "fragment counts")
    # A repeated label on disconnected islands can pass the endpoint check.
    # With equal endpoints on every holding link, equal counts rule this out
    # as long as labels have no gaps.
    flat = labels.reshape(-1, len(volume))
    present = np.zeros(flat.shape, dtype=bool)
    present[np.arange(len(flat))[:, None], flat] = True
    rebuilt = fragments(links, broken.reshape(-1, n), volume.astype(float))
    require(np.array_equal(present.sum(axis=1), flat.max(axis=1) + 1) and
            np.array_equal(rebuilt.max(axis=1), flat.max(axis=1)), "disconnected fragment labels")
    damage = ((labels != 0) * volume.astype(float)).sum(axis=2) / volume.sum(dtype=float)
    require(np.allclose(damage, a["broken_off"], atol=1e-6), "detached volume")
    return broken


def verify(s):
    i = s["id"]
    stem = f"{i:05d}"
    base = DATA / "samples_v2" / stem
    record = json.loads(base.with_suffix(".json").read_text(encoding="utf8"))
    meta = dict(SETTINGS, id=i, family=s["family"])
    if i == 1144:
        meta["mode_solver_fallback_shift"] = -1e-8
    require(s["status"] == "ok" and s["generator_version"] == 1 and
            record["status"] == "ok" and record["shape_generator_version"] == 1, "version/status")
    require(all(record[k] == value for k, value in meta.items()) and
            record.get("mode_solver_fallback_shift") == meta.get("mode_solver_fallback_shift"),
            "JSON settings")
    obj = (DATA / "shapes" / (stem + ".obj")).read_bytes()
    require(hashlib.md5(obj).hexdigest() == s["md5"] == record["shape_md5"], "OBJ checksum")
    buf = base.with_suffix(".npz").read_bytes()
    require(hashlib.md5(buf).hexdigest() == record["npz_md5"], "NPZ checksum")
    with np.load(io.BytesIO(buf), allow_pickle=False) as d:
        require(json.loads(d["meta"].item()) == meta, "NPZ settings")
        broken = checked_arrays(d, record["links"])
    patterns = np.packbits(broken, axis=-1)
    distinct = [len(set(map(bytes, patterns[:, j]))) for j in range(6)]
    require(distinct == [level["distinct_outcomes"] for level in record["levels"]], "variety")
    require(max(distinct) > 1, "no impact dependence at any strength")
    constant = [(i, SETTINGS["strengths"][j], int(broken[:, j].any(axis=1).sum()))
                for j, count in enumerate(distinct) if count == 1]
    return record["npz_md5"], [int(broken.sum()), broken.size, int((~broken.any(axis=-1)).sum())], constant


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ui.Run("RIFT-Arch v2 audit", OUT, steps=2) as run:
        with run.step("Validate manifest and file inventory"):
            shapes = [json.loads(line) for line in (DATA / "shapes.jsonl").read_text().splitlines()]
            ids = split_ids(shapes)
            for folder, ext in [("shapes", "obj"), ("samples_v2", "npz"), ("samples_v2", "json")]:
                names = {p.stem for p in (DATA / folder).glob(f"*.{ext}") if p.name != "_status.json"}
                require(names == {f"{i:05d}" for i in range(2000)}, f"{ext} inventory")
        totals = np.zeros(3, dtype=np.int64)
        constant = []
        fingerprint = hashlib.sha256()
        with run.step("Verify meshes, settings, checksums, labels and variety"):
            for s in run.track(sorted(shapes, key=lambda s: s["id"]), "Shapes"):
                try:
                    digest, counts, flags = verify(s)
                except Exception as error:
                    raise ValueError(f"ID {s['id']}: {error}") from error
                fingerprint.update(f"{s['id']} {s['family']} {s['md5']} {digest}\n".encode())
                totals += counts
                constant.extend(flags)
        require(fingerprint.hexdigest() == FINGERPRINT, "release has changed, review before splitting")
        manifest = dict(version="v2-family-v1", fingerprint=fingerprint.hexdigest(),
                        families=FAMILIES, ids=ids)
        SPLIT.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(manifest, sort_keys=True) + "\n").encode()
        if SPLIT.exists():
            require(SPLIT.read_bytes() == payload, "existing split or content changed, review first")
        else:
            SPLIT.write_bytes(payload)
        broken, links, intact = totals.tolist()
        summary = dict(shapes=len(shapes), cases=len(shapes)*300, broken=broken, links=links,
                       intact=intact, constant_shape_levels=constant, fingerprint=fingerprint.hexdigest())
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
        rows = [[part, len(group), len(group)*300] for part, group in ids.items()]
        run.table("Family split v1", ["Partition", "Shapes", "Cases"], rows)
        run.log_markdown(f"{broken:,} of {links:,} link labels break ({broken/links:.2%}). "
                         f"{intact:,} intact cases. {len(constant)} constant shape-strength pairs.")


if __name__ == "__main__":
    main()
