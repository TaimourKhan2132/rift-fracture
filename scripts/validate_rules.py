"""Run B1 and B2 on validation only. Requires audit_v2.py to have passed."""
import argparse
import hashlib
import json

import numpy as np

from audit_v2 import DATA, FAMILIES, FINGERPRINT, ROOT, SPLIT, require, split_ids
from fracture_metrics import fragments, scores
import ui


def verified_ids(*partitions):
    require(set(partitions) <= {"train", "validation"}, "test partition is sealed")
    manifest = json.loads(SPLIT.read_text())
    shapes = [json.loads(line) for line in (DATA / "shapes.jsonl").read_text().splitlines()]
    require(manifest["version"] == "v2-family-v1" and manifest["fingerprint"] == FINGERPRINT and
            manifest["ids"] == split_ids(shapes) and
            manifest["families"] == {k: list(v) for k, v in FAMILIES.items()},
            "unexpected split, run audit_v2.py")
    ids = {i for part in partitions for i in manifest["ids"][part]}
    # Check the bytes for every requested partition before running.
    release = hashlib.sha256()
    for shape in sorted(shapes, key=lambda s: s["id"]):
        i = shape["id"]
        path = DATA / "samples_v2" / f"{i:05d}.npz"
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        digest = record["npz_md5"]
        if i in ids:
            require(hashlib.md5(path.read_bytes()).hexdigest() == digest, f"changed file: {path}")
        release.update(f"{i} {shape['family']} {shape['md5']} {digest}\n".encode())
    require(release.hexdigest() == FINGERPRINT, "changed release, run audit_v2.py")
    return {part: manifest["ids"][part] for part in partitions}


def validation_ids():
    return verified_ids("validation")["validation"]


def fixed_groups(xyz):
    """B1: six farthest-point seeds, starting at cell zero, then nearest seed."""
    seeds = [0]
    for _ in range(5):
        dist2 = ((xyz[:, None] - xyz[seeds])**2).sum(axis=2)
        seeds.append(dist2.min(axis=1).argmax())
    return ((xyz[:, None] - xyz[seeds])**2).sum(axis=2).argmin(axis=1)[None, :]


def radius_groups(xyz, volume, hits, strengths):
    """B2: use the nearest cumulative volume to each target as the radius.

    The inner half-radius and outer shell form separate groups. Every quantity
    here is available before prediction, including the requested strength.
    """
    distance = np.linalg.norm(hits[:, None] - xyz, axis=2)
    order = np.argsort(distance, axis=1, kind="stable")
    sorted_dist = np.take_along_axis(distance, order, axis=1)
    share = np.cumsum(volume[order], axis=1) / volume.sum()
    share = np.pad(share, ((0, 0), (1, 0)))
    count = np.abs(share[:, None] - strengths[None, :, None]).argmin(axis=2)
    radii = np.take_along_axis(np.pad(sorted_dist, ((0, 0), (1, 0)), constant_values=-1),
                               count, axis=1)
    d, r = distance[:, None, :], radii[:, :, None]
    groups = np.where(d <= r/2, 2, np.where(d <= r, 1, 0))
    return groups.reshape(-1, len(xyz))


def evaluate(path):
    with np.load(path, allow_pickle=False) as d:
        xyz, volume, links = d["cell_centroid"], d["cell_volume"].astype(float), d["links"]
        hits, strength = d["hit_point"], d["strength"]
        truth = d["cell_fragment"].reshape(-1, len(xyz))
        broken = d["link_broken"].reshape(len(truth), -1)
    u, v = links.T

    def assemble(groups):
        return fragments(links, groups[:, u] != groups[:, v], volume)

    # Verify that evaluation reconstructs the teacher partition before scoring.
    rebuilt = fragments(links, broken, volume)
    require(np.all(scores(truth, rebuilt, links, volume)["ari"] == 1), f"rebuild failed: {path}")
    fixed = assemble(fixed_groups(xyz))
    radius = assemble(radius_groups(xyz, volume, hits, strength))
    # Shift by one full hit so the control preserves strength and shape.
    predictions = {"hold": np.zeros_like(truth), "B1": np.broadcast_to(fixed, truth.shape),
                   "B2": radius, "B2_wrong_hit": np.roll(radius, len(strength), axis=0)}
    return {name: scores(truth, pred, links, volume) for name, pred in predictions.items()}


def summarize(totals):
    tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
    denom = 2*tp + fp + fn
    return dict(ari=totals["ari"]/totals["cases"], iou=totals["iou"]/totals["cases"],
                count_mae=totals["count_error"]/totals["cases"],
                f1=2*tp/denom if denom else None, accuracy=1-(fp+fn)/totals["links"],
                counts={k: int(totals[k]) for k in ("tp", "fp", "fn", "links", "cases")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="first five validation shapes")
    args = parser.parse_args()
    ids = validation_ids()
    if args.pilot:
        ids = ids[:5]
    out = ROOT / "outputs" / ("rules_pilot" if args.pilot else "rules_validation")
    out.mkdir(parents=True, exist_ok=True)
    totals = {}
    with ui.Run("RIFT validation: fixed groups and radius rule", out, steps=1) as run:
        with run.step("Check reconstruction and score identical impacts"):
            for i in run.track(ids, "Slabs"):
                result = evaluate(DATA / "samples_v2" / f"{i:05d}.npz")
                for name, metrics in result.items():
                    acc = totals.setdefault(name, {"cases": 0})
                    acc["cases"] += len(metrics["ari"])
                    for key, values in metrics.items():
                        acc[key] = acc.get(key, 0) + values.sum().item()
        summary = {k: summarize(v) for k, v in totals.items()}
        report = dict(split="v2-family-v1", partition="validation", ids=ids,
                      fingerprint=FINGERPRINT, results=summary)
        (out / "summary.json").write_text(json.dumps(report, indent=2))
        cols = ["Rule", "ARI", "Link F1", "Volume IoU", "Count MAE", "Accuracy"]
        rows = [[name] + [f"{v[k]:.4f}" if v[k] is not None else "n/a"
                          for k in ("ari", "f1", "iou", "count_mae", "accuracy")]
                for name, v in summary.items()]
        run.table(f"{len(ids)} validation slabs", cols, rows)
        run.log_markdown("\n".join("| " + " | ".join(row) + " |"
                                   for row in [cols, ["---"]*len(cols)] + rows))


if __name__ == "__main__":
    main()
