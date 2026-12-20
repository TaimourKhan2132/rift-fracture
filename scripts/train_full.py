"""Train the pilot's MLP and GNN on every training case, on the GPU, and track validation.

Same split, model, inputs, loss weight and seed as train_pilot.py. What changes: every
pass visits all 300 cases of all 1,200 training shapes (the pilot saw 6% of them in
total), for many passes. Validation (slabs only; arches and beams stay sealed) is
scored every few passes, and the best pass by validation ARI is kept.

Run in rift-train-gpu:  python scripts/train_full.py [--epochs 20] [--every 2]
Run 2 (cosine learning rate, width 64, three seeds):
    python scripts/train_full.py --width 64 --cosine --seeds 2026,2027,2028 --every 4 --out phase2_run2
Run 3 (no absolute cell positions, width 24, cosine, three seeds, 12 passes):
    python scripts/train_full.py --no-xyz --cosine --seeds 2026,2027,2028 --epochs 12 --every 2 --out phase2_run3
"""
import argparse
import json
import math
import time
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

import ui
from audit_v2 import FINGERPRINT, ROOT
from check_impact import SEED
from rift_model import LinkModel, Shape
from train_pilot import POS_WEIGHT, LR, score_mask
from validate_rules import summarize, verified_ids

OUT = ROOT / "outputs/phase2_full"   # --out changes the folder
DEPTH = {"MLP": 0, "GNN": 4}
CUTOFFS = (.5, .6, .7)
ROWS_PER_STEP = 100          # 3 steps per shape per pass, each a random third of its 300 cases


class NoXYZModel(LinkModel):
    """LinkModel without absolute cell positions as cell inputs (6 instead of 9).

    Cells still see size, offset to the hit, distance to the hit and strength; the link
    head is unchanged. Absolute position can let the model learn where the training
    families have their cells, which does not carry over to new families.
    """
    def __init__(self, depth=4, width=24):
        super().__init__(depth, width)
        self.encode = torch.nn.Linear(6, width)

    def forward(self, xyz, volume, links, area, adj, hits, strength):
        batch = len(hits)
        def repeat(features):
            return features.unsqueeze(0).expand(batch, -1, -1)

        rel = xyz - hits[:, None, :]
        distance = rel.norm(dim=-1, keepdim=True)
        size = volume / volume.mean()
        power = strength[:, None, None] / .12
        x = torch.cat((repeat(size[:, None]), rel, distance, power.expand_as(distance)), dim=-1)
        x = self.encode(x).relu()
        for layer in self.layers:
            x = x + layer(torch.cat((x, adj @ x), dim=-1)).relu()

        u, v = links.T
        a, b = x.index_select(1, u), x.index_select(1, v)
        midpoint = (xyz[u] + xyz[v]) * .5
        radius = (midpoint - hits[:, None, :]).norm(dim=-1, keepdim=True)
        length = (xyz[u] - xyz[v]).norm(dim=-1)
        geom = repeat(torch.stack((area / area.mean(), length * 10), dim=1))
        scaled = radius / volume.mean().pow(1/3)
        features = torch.cat(((a+b)*.5, (a-b).abs(), geom, radius, scaled,
                              power.expand_as(radius)), dim=-1)
        return self.head(features).squeeze(-1)


class OnDevice:
    """One shape's tensors on the GPU; the CPU Shape is kept for fragment scoring."""
    def __init__(self, shape, device):
        self.cpu = shape
        self.parts = [t.to(device) for t in (shape.xyz, shape.volume, shape.links,
                                             shape.area, shape.adj)]
        self.hits = shape.hits.to(device)
        self.strength = shape.strength.to(device)
        self.target = shape.target.to(device)

    def inputs(self, rows):
        return (*self.parts, self.hits[rows // 6], self.strength[rows % 6])


def load(ids, device, run, name):
    return [OnDevice(Shape(int(i)), device) for i in run.track(ids, name)]


@torch.no_grad()
def validate(model, shapes, weight):
    """Validation loss, then fragment scores at each cutoff on all 300 cases per slab."""
    model.eval()
    totals = {p: Counter() for p in CUTOFFS}
    loss, n = 0., 0
    for g in shapes:
        rows = torch.arange(300, device=g.target.device)
        logits = torch.cat([model(*g.inputs(r)) for r in rows.split(150)])
        loss += F.binary_cross_entropy_with_logits(logits, g.target.float(), pos_weight=weight,
                                                   reduction="sum").item()
        n += g.target.numel()
        logits = logits.cpu().numpy()
        for p in CUTOFFS:
            totals[p].update(score_mask(g.cpu, logits > math.log(p / (1 - p))))
    model.train()
    out = {}
    for p, stat in totals.items():
        r = summarize(stat)
        r["mean_fragments"] = stat["pieces"] / stat["cases"]
        out[str(p)] = r
    return loss / n, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--every", type=int, default=2, help="validate every N passes")
    parser.add_argument("--models", default="MLP,GNN")
    parser.add_argument("--width", type=int, default=24, help="hidden width (pilot: 24)")
    parser.add_argument("--cosine", action="store_true", help="cosine decay of the learning rate to 0")
    parser.add_argument("--seeds", default=str(SEED), help="comma-separated seeds, one run each")
    parser.add_argument("--out", default="phase2_full", help="folder under outputs/")
    parser.add_argument("--no-xyz", action="store_true",
                        help="drop absolute cell positions from the cell inputs (run 3)")
    parser.add_argument("--max-shapes", type=int, default=0, help="quick test: use only N train/val shapes")
    args = parser.parse_args()
    global OUT
    OUT = ROOT / "outputs" / args.out
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU: run this in the rift-train-gpu environment.")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [(n, int(sd)) for n in args.models.split(",") for sd in args.seeds.split(",")]
    names = [f"{n}_s{sd}" for n, sd in runs]
    weight = torch.tensor(POS_WEIGHT, device=device)
    with ui.Run("RIFT Phase 2 full GPU run", OUT, steps=3) as run:
        with run.step("Verify files and load train and validation shapes to the GPU"):
            ids = verified_ids("train", "validation")
            if args.max_shapes:
                ids = {k: v[:args.max_shapes] for k, v in ids.items()}
            train = load(ids["train"], device, run, "Train shapes")
            val = load(ids["validation"], device, run, "Validation slabs")
        history, best = [], {}
        with run.step(f"Train {len(runs)} runs for {args.epochs} passes on all training cases"):
            for (kind, seed), name in zip(runs, names):
                torch.manual_seed(seed)
                model = (NoXYZModel if args.no_xyz else LinkModel)(DEPTH[kind], width=args.width).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=LR)
                total = args.epochs * len(train) * math.ceil(300 / ROWS_PER_STEP)
                sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, total) if args.cosine else None)
                rng = np.random.default_rng(seed)
                best[name] = dict(ari=-1.)
                for epoch in range(1, args.epochs + 1):
                    t0 = time.time()
                    stat = Counter()
                    for k in rng.permutation(len(train)):
                        g = train[k]
                        perm = torch.from_numpy(rng.permutation(300)).to(device)
                        for rows in perm.split(ROWS_PER_STEP):
                            opt.zero_grad(set_to_none=True)
                            logits = model(*g.inputs(rows))
                            target = g.target[rows]
                            loss = F.binary_cross_entropy_with_logits(logits, target.float(),
                                                                      pos_weight=weight)
                            loss.backward()
                            opt.step()
                            if sched:
                                sched.step()
                            mask = logits.detach() > 0
                            stat.update(loss=loss.item(), steps=1,
                                        tp=int((mask & target).sum()),
                                        predicted=int(mask.sum()), actual=int(target.sum()))
                    if not math.isfinite(stat["loss"]):
                        raise FloatingPointError("nonfinite loss")
                    entry = dict(name=name, epoch=epoch, seconds=round(time.time() - t0, 1),
                                 train_loss=stat["loss"] / stat["steps"],
                                 train_raw_f1=2 * stat["tp"] / (stat["predicted"] + stat["actual"]))
                    if epoch % args.every == 0 or epoch == args.epochs:
                        vloss, scores = validate(model, val, weight)
                        entry.update(val_loss=vloss, val=scores)
                        s = scores["0.6"]
                        run.note(f"{name} pass {epoch}: train loss {entry['train_loss']:.4f}, "
                                 f"val loss {vloss:.4f}; at 0.6 F1 {s['f1']:.4f}, ARI {s['ari']:.4f}, "
                                 f"IoU {s['iou']:.4f}, pieces {s['mean_fragments']:.2f} "
                                 f"({entry['seconds']} s/pass)")
                        top = max(scores.values(), key=lambda r: r["ari"])
                        if top["ari"] > best[name]["ari"]:
                            best[name] = dict(ari=top["ari"], epoch=epoch)
                            torch.save(dict(model=model.state_dict(), depth=DEPTH[kind], width=args.width,
                                            no_xyz=args.no_xyz, epoch=epoch, fingerprint=FINGERPRINT),
                                       OUT / f"{name}_best.pt")
                    else:
                        run.note(f"{name} pass {epoch}: train loss {entry['train_loss']:.4f} "
                                 f"({entry['seconds']} s)")
                    history.append(entry)
                    (OUT / "history.json").write_text(json.dumps(history, indent=2))
                torch.save(dict(model=model.state_dict(), depth=DEPTH[kind], width=args.width, no_xyz=args.no_xyz, epoch=args.epochs,
                                fingerprint=FINGERPRINT), OUT / f"{name}_last.pt")
        with run.step("Summarize the best validation pass of each model"):
            rows = []
            for name in names:
                e = next(h for h in history if h["name"] == name and h["epoch"] == best[name]["epoch"])
                for p in CUTOFFS:
                    s = e["val"][str(p)]
                    rows.append([name, str(best[name]["epoch"]), str(p)] +
                                [f"{s[k]:.4f}" for k in ("f1", "ari", "iou", "count_mae")] +
                                [f"{s['mean_fragments']:.2f}"])
            columns = ["Model", "Pass", "Cutoff", "F1", "ARI", "IoU", "Count MAE", "Pieces"]
            run.table("Validation slabs, best pass by ARI (teacher: 7.92 pieces)", columns, rows)
            # The last pass needs no choice on validation: average it over the seeds.
            keys = ("f1", "ari", "iou", "count_mae", "mean_fragments")
            final = []
            for kind in dict.fromkeys(k for k, _ in runs):
                for p in CUTOFFS:
                    vals = np.array([[h["val"][str(p)][k] for k in keys] for h in history
                                     if h["name"].startswith(kind + "_s") and h["epoch"] == args.epochs])
                    mean, sd = vals.mean(0), vals.std(0)
                    final.append([kind, str(len(vals)), str(p)] +
                                 [f"{m:.4f} ± {d:.4f}" for m, d in zip(mean, sd)])
            fcols = ["Model", "Seeds", "Cutoff", "F1", "ARI", "IoU", "Count MAE", "Pieces"]
            run.table(f"Validation slabs, last pass {args.epochs}, mean ± sd over seeds", fcols, final)
            run.log_markdown("\n".join("| " + " | ".join(r) + " |"
                                       for r in [columns, ["---"] * len(columns)] + rows) +
                             "\n\n" + "\n".join("| " + " | ".join(r) + " |"
                                                for r in [fcols, ["---"] * len(fcols)] + final))
            (OUT / "summary.json").write_text(json.dumps(dict(
                seeds=args.seeds, width=args.width, cosine=args.cosine, no_xyz=args.no_xyz, epochs=args.epochs,
                rows_per_step=ROWS_PER_STEP, pos_weight=POS_WEIGHT,
                lr=LR, split="v2-family-v1", fingerprint=FINGERPRINT, device=torch.cuda.get_device_name(0),
                torch=torch.__version__, best=best), indent=2))


if __name__ == "__main__":
    main()
