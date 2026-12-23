"""Overnight GPU queue. Reads settings from outputs/night/jobs.jsonl and trains one model per line.

    python scripts/night_train.py --until 09:30

A job is a name plus settings from night_model.DEFAULTS, nothing else: this script never runs
code from the queue. Lines may be added while it runs. Finished jobs are skipped, so it can be
restarted. To stop early, create an empty file outputs/night/STOP or close the window.
Trains on the training split and scores slabs. Arches and beams stay sealed (verified_ids refuses them).
"""
import argparse
import copy
import ctypes
import json
import math
import re
import sys
import time
import traceback
from datetime import datetime, timedelta

import numpy as np
import torch

from audit_v2 import DATA, FINGERPRINT, ROOT
from night_model import DEFAULTS, NightModel, decodings, loss_terms, random_turns, score, stiffness
from validate_rules import radius_groups, verified_ids

OUT = ROOT / "outputs/night"
STRENGTHS = 6


def read_config(job):
    """Fill in defaults. Refuse unknown names and wrong types."""
    job = dict(job)
    name = job.pop("name")
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,60}", name):
        raise ValueError(f"bad job name {name!r}")
    cfg = dict(DEFAULTS)
    for key, value in job.items():
        if key not in DEFAULTS:
            raise ValueError(f"unknown setting {key!r}")
        kind = type(DEFAULTS[key])
        if kind is float and type(value) is int:
            value = float(value)
        if type(value) is not kind:
            raise ValueError(f"{key} must be {kind.__name__}")
        cfg[key] = value
    return name, cfg


class Data:
    """Every shape of the training and validation splits, padded and kept on one device."""
    def __init__(self, device, limit=0):
        ids = verified_ids("train", "validation")
        family = {s["id"]: s["family"] for s in
                  map(json.loads, (DATA / "shapes.jsonl").read_text().splitlines())}
        if limit:
            ids = {k: v[::max(1, len(v) // limit)][:limit] for k, v in ids.items()}
        self.ids = np.array(ids["train"] + ids["validation"])
        self.family = np.array([family[i] for i in self.ids])
        self.is_train = np.arange(len(self.ids)) < len(ids["train"])
        raw = []
        for i in self.ids:
            with np.load(DATA / "samples_v2" / f"{i:05d}.npz", allow_pickle=False) as d:
                raw.append([d[k] for k in ("cell_centroid", "cell_volume", "links", "link_area",
                                           "hit_point", "strength", "cell_fragment")])
        xyz, volume, links, area, hits, strength, frag = zip(*raw)
        n, longest = xyz[0].shape[0], max(map(len, links))
        self.device = device

        def put(x, dtype):
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
        self.xyz, self.volume = put(np.stack(xyz), torch.float32), put(np.stack(volume), torch.float32)
        self.hits, self.strength = put(np.stack(hits), torch.float32), put(np.stack(strength), torch.float32)
        self.frag = put(np.stack(frag).reshape(len(raw), -1, n), torch.uint8)
        self.links = torch.zeros(len(raw), longest, 2, dtype=torch.long, device=device)
        self.area = torch.zeros(len(raw), longest, device=device)
        self.mask = torch.zeros(len(raw), longest, dtype=torch.bool, device=device)
        self.adj = torch.zeros(len(raw), n, n, dtype=torch.bool, device=device)
        for k, (l, a) in enumerate(zip(links, area)):
            self.links[k, :len(l)] = put(l, torch.long)
            self.area[k, :len(l)] = put(a, torch.float32)
            self.mask[k, :len(l)] = True
            u, v = self.links[k, :len(l)].T
            self.adj[k, u, v] = self.adj[k, v, u] = True
        self.area_mean = self.area.sum(1) / self.mask.sum(1)
        touching = torch.zeros(len(raw), n, device=device)
        for e in (0, 1):
            touching.scatter_add_(1, self.links[..., e], self.area)
        self.geo = torch.stack((touching / self.volume.pow(2 / 3) / 5, self.adj.sum(-1) / 12.), -1)

        self.spread = self.weak = None

    def add_stiffness(self):
        """Only for elastic models: 256 x 256 solves, about a minute for all shapes on a CPU."""
        if self.spread is None:
            parts = [stiffness(self.xyz[k:k+1], self.volume[k:k+1], self.links[k:k+1], self.area[k:k+1],
                               self.mask[k:k+1]) for k in range(len(self.ids))]
            self.spread, self.weak = (torch.cat(p) for p in zip(*parts))

    def graph(self, k, attention=False):
        """Geometry of the shapes in k, trimmed to the longest link list among them."""
        longest = int(self.mask[k].sum(1).max())
        adj = self.adj[k].float()
        g = dict(xyz=self.xyz[k], volume=self.volume[k], links=self.links[k, :longest],
                 area=self.area[k, :longest], mask=self.mask[k, :longest], area_mean=self.area_mean[k],
                 geo=self.geo[k], adj=adj / adj.sum(-1, keepdim=True).clamp_min(1))
        if self.spread is not None:
            g.update(spread=self.spread[k], weak=self.weak[k, :longest])
        if attention:
            g["gap"] = torch.cdist(g["xyz"], g["xyz"]) / self.volume[k].mean(-1).pow(1/3)[:, None, None]
        return g

    def impacts(self, k, rows):
        """Row 6*h+s is hit h at strength s, the numbering used in rift_model.Shape."""
        hits = self.hits[k].gather(1, (rows // STRENGTHS)[..., None].expand(-1, -1, 3))
        frag = self.frag[k].gather(1, rows[..., None].expand(-1, -1, self.frag.shape[-1])).long()
        return hits, self.strength[k].gather(1, rows % STRENGTHS), frag


def finish(totals):
    result = {}
    for way, t in totals.items():
        n, f1 = t["cases"], 2 * t["tp"] + t["fp"] + t["fn"]
        result[way] = dict(f1=2 * t["tp"] / f1 if f1 else None, ari=t["ari"] / n, iou=t["iou"] / n,
                           count_mae=t["count_error"] / n, pieces=t["pieces"] / n)
    return result


def tally(totals, way, s):
    t = totals.setdefault(way, dict(cases=0))
    t["cases"] += len(s["ari"])
    for key, values in s.items():
        t[key] = t.get(key, 0.) + values.sum().item()


@torch.inference_mode()
def evaluate(model, data, which, cfg):
    """Score all 300 impacts of every shape in `which`. Also keeps ARI and IoU per shape."""
    model.eval()
    totals, per_shape = {}, {}
    rows = torch.arange(300, device=data.device)[None]
    for k in which:
        k = torch.tensor([int(k)], device=data.device)
        g = data.graph(k, cfg["attention"])
        hits, strength, frag = data.impacts(k, rows)
        chunks = [model(g, h, s) for h, s in zip(hits.split(75, 1), strength.split(75, 1))]
        out = {key: torch.cat([c[key][0] for c in chunks]) for key in chunks[0]}
        links, mask = g["links"].expand(300, -1, 2), g["mask"].expand(300, -1)
        volume = g["volume"].expand(300, -1)
        for way, broken in decodings(out, links).items():
            s = score(links, mask, broken & mask, volume, frag[0])
            tally(totals, way, s)
            per_shape.setdefault(way, []).append([round(s[m].mean().item(), 5) for m in ("ari", "iou")])
    model.train()
    return finish(totals), per_shape


def rule_scores(data, which):
    """The radius rule through this file's scoring: must reproduce ARI 0.6353 on the 300 slabs."""
    totals = {}
    for k in which:
        g = data.graph(torch.tensor([int(k)], device=data.device))
        groups = radius_groups(data.xyz[k].cpu().numpy(), data.volume[k].cpu().numpy().astype(float),
                               data.hits[k].cpu().numpy(), data.strength[k].cpu().numpy())
        groups = torch.as_tensor(groups, device=data.device)
        links, mask = g["links"].expand(300, -1, 2), g["mask"].expand(300, -1)
        broken = groups.gather(1, links[..., 0]) != groups.gather(1, links[..., 1])
        tally(totals, "B2", score(links, mask, broken & mask, g["volume"].expand(300, -1), data.frag[k].long()))
    return finish(totals)["B2"]


def train(name, cfg, data, deadline):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    train_on = np.flatnonzero(data.is_train & (data.family != cfg["holdout"]))
    sets = dict(slab=np.flatnonzero(~data.is_train))
    if cfg["holdout"]:
        sets["holdout"] = np.flatnonzero(data.is_train & (data.family == cfg["holdout"]))
        if not len(sets["holdout"]):
            raise ValueError(f"{cfg['holdout']!r} is not a training family")
    if cfg["elastic"]:
        data.add_stiffness()
    model = NightModel(cfg).to(data.device)
    average = copy.deepcopy(model) if cfg["ema"] else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    per_pass = 300 // cfg["cases"] * math.ceil(len(train_on) / cfg["shapes"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["passes"] * per_pass)
    history = []
    for epoch in range(1, cfg["passes"] + 1):
        started, total, steps = time.time(), 0., 0
        # Every pass visits all 300 impacts of every training shape once, in mixed batches.
        order = torch.as_tensor(np.stack([rng.permutation(300) for _ in train_on]), device=data.device)
        for part in range(300 // cfg["cases"]):
            for pick in np.array_split(rng.permutation(len(train_on)), math.ceil(len(train_on) / cfg["shapes"])):
                k = torch.as_tensor(train_on[pick], device=data.device)
                rows = order[torch.as_tensor(pick, device=data.device),
                             part * cfg["cases"]:(part + 1) * cfg["cases"]]
                hits, strength, frag = data.impacts(k, rows)
                g = data.graph(k, cfg["attention"])
                turn = random_turns(len(k), data.device) if cfg["direction"] == "aug" else None
                loss = loss_terms(cfg, model(g, hits, strength, turn), g, frag)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                schedule.step()
                if average is not None:
                    with torch.no_grad():
                        for old, new in zip(average.parameters(), model.parameters()):
                            old.lerp_(new, 1 - cfg["ema"])
                total += loss.detach()
                steps += 1
        total = float(total) / steps
        if not math.isfinite(total):
            raise FloatingPointError("loss is not finite")
        entry = dict(epoch=epoch, loss=total, seconds=round(time.time() - started, 1))
        last = epoch == cfg["passes"]
        if last or epoch % 4 == 0:
            scored = average if average is not None else model
            for part, which in sets.items():
                entry[part], per_shape = evaluate(scored, data, which, cfg)
                if last:
                    (out / f"per_shape_{part}.json").write_text(json.dumps(
                        dict(ids=data.ids[which].tolist(), scores=per_shape)))
            best = max(entry["slab"], key=lambda w: entry["slab"][w]["ari"])
            s = entry["slab"][best]
            print(f"   {name} pass {epoch}/{cfg['passes']}: loss {total:.4f}, {best}: ARI {s['ari']:.4f} "
                  f"IoU {s['iou']:.4f} F1 {s['f1'] or 0:.4f} pieces {s['pieces']:.1f} ({entry['seconds']} s/pass)", flush=True)
        else:
            print(f"   {name} pass {epoch}/{cfg['passes']}: loss {total:.4f} ({entry['seconds']} s)", flush=True)
        history.append(entry)
        if datetime.now() > deadline and not last:
            raise TimeoutError("reached --until before the last pass")
    keep = average if average is not None else model
    torch.save(dict(model=keep.state_dict(), config=cfg, fingerprint=FINGERPRINT), out / "model.pt")
    (out / "result.json").write_text(json.dumps(dict(
        name=name, config=cfg, parameters=sum(p.numel() for p in model.parameters()), split="v2-family-v1",
        fingerprint=FINGERPRINT, torch=str(torch.__version__), history=history), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--until", default="09:30", help="stop at this clock time (24 h)")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--limit", type=int, default=0, help="code test: this many shapes per split")
    parser.add_argument("--once", action="store_true", help="leave when the queue is empty instead of waiting")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("PyTorch cannot see the GPU. Is this the .venv Python?")
    hour, minute = map(int, args.until.split(":"))
    deadline = datetime.now().replace(hour=hour, minute=minute, second=0)
    if deadline <= datetime.now():
        deadline += timedelta(days=1)
    if sys.platform == "win32":  # keep Windows awake while this window is open; undone on exit
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Device: {torch.cuda.get_device_name(0) if args.device == 'cuda' else 'CPU'}. Runs until {deadline:%a %H:%M}.")
    print("Checking and loading 1,500 shapes ...", flush=True)
    data = Data(args.device, args.limit)
    rule = rule_scores(data, np.flatnonzero(~data.is_train))
    print("Radius rule on slabs: " + ", ".join(f"{k} {v:.4f}" for k, v in rule.items()), flush=True)
    if not args.limit and (abs(rule["ari"] - .6353) > 2e-4 or abs(rule["f1"] - .4831) > 2e-4):
        sys.exit("The radius rule does not match docs/data-log.md, so the scoring cannot be trusted. Stopping.")
    (OUT / "rule.json").write_text(json.dumps(rule))
    waiting = False
    while datetime.now() < deadline and not (OUT / "STOP").exists():
        queue = OUT / "jobs.jsonl"
        job = None
        for line in queue.read_text(encoding="utf8").splitlines() if queue.exists() else []:
            try:
                candidate = json.loads(line)
                folder = OUT / str(candidate["name"])
            except (ValueError, KeyError, TypeError):
                continue  # a line still being written
            if re.fullmatch(r"[A-Za-z0-9_\-]{1,60}", str(candidate["name"])) and \
                    not (folder / "result.json").exists() and not (folder / "error.txt").exists():
                job = candidate
                break
        if job is None:
            if args.once:
                break
            if not waiting:
                print("Queue empty. Waiting for more jobs.", flush=True)
            waiting = True
            time.sleep(20)
            continue
        waiting = False
        try:
            name, cfg = read_config(job)
            print(f"{datetime.now():%H:%M} start {name}", flush=True)
            train(name, cfg, data, deadline)
        except TimeoutError as stop:
            print(stop)
            break
        except Exception:  # one bad job must not end the night
            folder = OUT / job["name"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
            traceback.print_exc()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    print("Night queue finished. You can close this window.")


if __name__ == "__main__":
    main()
