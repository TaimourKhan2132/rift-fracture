"""Overnight GPU queue. Reads settings from outputs/night/jobs.jsonl and trains one model per line.

    python scripts/night_train.py --until 09:30

A job is a name plus settings from big_model.DEFAULTS, nothing else: this script never runs
code from the queue. Lines may be added while it runs. Finished jobs are skipped, so it can be
restarted. Empty files in outputs/night steer it: STOP ends the night, SKIP drops the running job,
RESTART leaves after the running job so the launcher starts the newest version of this script.
Each job also has its own time budget (`minutes`): the learning rate reaches zero on time.
Every finished model is also shipped to the browser viewer (outputs/viewer/index.html).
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
from big_model import DEFAULTS, BigModel, decodings, load, loss_terms, prune
from impact_physics import all_physics
from night_model import score
from ship_model import HitPart, ShapePart, put_viewer_beside_models, ship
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

        self.r, self.sigma, self.loose = all_physics(self.ids, DATA / "samples_v2", device, OUT / f"physics_{len(self.ids)}.npz")

    def graph(self, k):
        """Geometry of the shapes in k, trimmed to the longest link list among them."""
        longest = int(self.mask[k].sum(1).max())
        adj = self.adj[k].float()
        g = dict(xyz=self.xyz[k], volume=self.volume[k], links=self.links[k, :longest],
                 area=self.area[k, :longest], mask=self.mask[k, :longest], area_mean=self.area_mean[k],
                 geo=self.geo[k], adj=adj / adj.sum(-1, keepdim=True).clamp_min(1))
        return g

    def impacts(self, k, rows, g):
        """Row 6*h+s is hit h at strength s, as in rift_model.Shape. Puts the hits' physics into g."""
        h, level = rows // STRENGTHS, rows % STRENGTHS
        hits = self.hits[k].gather(1, h[..., None].expand(-1, -1, 3))
        cells = self.frag.shape[-1]
        g.update(r=self.r[k].gather(1, h[..., None].expand(-1, -1, cells)), sigma=self.sigma[k].gather(1, level),
                 loose=self.loose[k].gather(1, rows[..., None].expand(-1, -1, cells)))
        frag = self.frag[k].gather(1, rows[..., None].expand(-1, -1, self.frag.shape[-1])).long()
        return hits, self.strength[k].gather(1, level), frag


def amp(device):
    """Half precision on the GPU only: about twice as fast."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")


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
        g, chunks, frags = data.graph(k), [], []
        for part in rows.split(50, 1):
            hits, strength, frag = data.impacts(k, part, g)
            with amp(data.device):
                chunks.append(model(g, hits, strength))
            frags.append(frag)
        frag = torch.cat(frags, 1)
        out = {key: torch.cat([c[key][0] for c in chunks]) for key in chunks[0]}
        links, mask = g["links"].expand(300, -1, 2), g["mask"].expand(300, -1)
        volume = g["volume"].expand(300, -1)
        for way, broken in decodings(out, links, cfg["pos_weight"]).items():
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


@torch.inference_mode()
def latency(folder, data):
    """Milliseconds for one hit on this laptop: GPU, and CPU with one thread and with four."""
    model, result = load(folder / "model.pt"), {}
    k = torch.tensor([0], device=data.device)
    g = data.graph(k)
    hits, strength, _ = data.impacts(k, torch.zeros(1, 1, dtype=torch.long, device=data.device), g)
    cell, link, pair = model.inputs({key: v.cpu() for key, v in g.items()}, hits.cpu(), strength.cpu())
    given = [cell[0, 0], link[0, 0], None, g["adj"][0].cpu(), *g["links"][0].cpu().T]
    for name, device, threads in (("gpu", "cuda", 0), ("cpu_1_thread", "cpu", 1), ("cpu_4_threads", "cpu", 4)):
        if device == "cuda" and data.device != "cuda":
            continue
        before = torch.get_num_threads()
        if threads:
            torch.set_num_threads(threads)
        shape, hit = ShapePart(model).to(device).eval(), HitPart(model).to(device).eval()
        x = [t if t is None else t.to(device) for t in given]
        wait = torch.cuda.synchronize if device == "cuda" else (lambda: None)

        def timed(run, count):
            times = []
            for _ in range(count):
                started = time.perf_counter()
                run()
                wait()
                times.append(1000 * (time.perf_counter() - started))
            return round(float(np.median(times[count // 4:])), 3)
        x[2] = shape(pair[0].to(device))
        # On the GPU the answer must come back to the CPU, where the pieces are grouped.
        result[name] = dict(per_hit=timed(lambda: [o.cpu() for o in hit(*x)], 60), per_object=timed(lambda: shape(pair[0].to(device)), 12))
        torch.set_num_threads(before)
    (folder / "latency.json").write_text(json.dumps(result))
    print(f"   {folder.name}: " + ", ".join(f"{k} {v['per_hit']} ms per hit" for k, v in result.items()), flush=True)


class Skip(Exception):
    pass


def train(name, cfg, data, deadline):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    device = data.device
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    pool = np.flatnonzero(data.is_train & (data.family != cfg["holdout"]))
    sets = dict(slab=np.flatnonzero(~data.is_train))
    if cfg["holdout"]:
        sets["holdout"] = np.flatnonzero(data.is_train & (data.family == cfg["holdout"]))
        if not len(sets["holdout"]):
            raise ValueError(f"{cfg['holdout']!r} is not a training family")
    if cfg["seen_test"]:
        sets["seen"], pool = pool[::8], np.delete(pool, np.s_[::8])
    train_on = np.sort(np.random.default_rng(0).permutation(pool)[:round(len(pool) * cfg["fraction"])])
    if cfg["start"]:
        saved = torch.load(OUT / cfg["start"] / "model.pt", map_location="cpu", weights_only=True)
        for key in ("width", "depth", "heads", "expand", "physics"):
            cfg[key] = saved["config"][key]
        state, inner = prune(saved["model"], cfg, cfg["keep_layers"], cfg["keep_ffn"])
        model = BigModel(cfg, inner)
        model.load_state_dict(state)
    else:
        inner = [cfg["expand"] * cfg["width"]] * cfg["depth"]
        model = BigModel(cfg)
    model.to(device)
    teacher = load(OUT / cfg["teach"] / "model.pt", device) if cfg["teach"] else None
    average = copy.deepcopy(model)
    wide = [p for p in model.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([dict(params=wide, weight_decay=cfg["decay"]),
                             dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.)], lr=cfg["lr"])
    size = sum(p.numel() for p in model.parameters())
    per_pass = 300 // cfg["cases"] * math.ceil(len(train_on) / cfg["shapes"])
    planned, step, began, history, epoch, done = cfg["passes"] * per_pass, 0, time.time(), [], 0, 0.
    print(f"   {size:,} parameters, {len(train_on)} shapes, {planned} steps or {cfg['minutes']:.0f} minutes", flush=True)
    while done < 1:
        epoch += 1
        started, total, steps = time.time(), 0., 0
        order = torch.as_tensor(np.stack([rng.permutation(300) for _ in train_on]), device=device)
        for part in range(300 // cfg["cases"]):
            for pick in np.array_split(rng.permutation(len(train_on)), math.ceil(len(train_on) / cfg["shapes"])):
                # Progress runs on steps or on the clock, whichever is ahead, so every job ends on time.
                done = max(step / planned, (time.time() - began) / 60 / cfg["minutes"])
                if done >= 1:
                    break
                for group in opt.param_groups:
                    group["lr"] = cfg["lr"] * min(1, (step + 1) / 300) * (.01 + .99 * .5 * (1 + math.cos(math.pi * done)))
                k = torch.as_tensor(train_on[pick], device=device)
                rows = order[torch.as_tensor(pick, device=device), part * cfg["cases"]:(part + 1) * cfg["cases"]]
                g = data.graph(k)
                hits, strength, frag = data.impacts(k, rows, g)
                with amp(device):
                    result = model(g, hits, strength)
                    if teacher is not None:
                        with torch.no_grad():
                            soft = teacher(g, hits, strength)
                loss, hard = loss_terms(cfg, result, g, frag, None if teacher is None else soft)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                step += 1
                with torch.no_grad():
                    keep = min(cfg["ema"], (step + 1) / (step + 10))
                    torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - keep)
                total += hard
                steps += 1
                if step % 50 == 0 and (OUT / "SKIP").exists():
                    (OUT / "SKIP").unlink()
                    raise Skip(f"skipped at step {step}")
            if done >= 1:
                break
        if steps:
            total = float(total) / steps
            if not math.isfinite(total):
                raise FloatingPointError("loss is not finite")
            history.append(dict(epoch=epoch, loss=total, steps=steps, seconds=round(time.time() - started, 1)))
            print(f"   {name}: {100 * min(done, 1):.0f}% done, loss {total:.4f}, {1000 * (time.time() - started) / steps:.0f} ms/step", flush=True)
            (out / "progress.json").write_text(json.dumps(dict(done=done, step=step, history=history)))
        if step >= planned:
            break
        if datetime.now() > deadline:
            raise TimeoutError("reached --until")
    trained = time.time() - began
    final = {}
    for part, which in sets.items():
        final[part], per_shape = evaluate(average, data, which, cfg)
        (out / f"per_shape_{part}.json").write_text(json.dumps(dict(ids=data.ids[which].tolist(), scores=per_shape)))
        best = max(final[part], key=lambda w: final[part][w]["ari"])
        s = final[part][best]
        print(f"   {name} {part}: {best}: ARI {s['ari']:.4f} IoU {s['iou']:.4f} F1 {s['f1'] or 0:.4f} "
              f"pieces {s['pieces']:.1f}", flush=True)
    torch.save(dict(model=average.state_dict(), config=cfg, inner=inner, fingerprint=FINGERPRINT), out / "model.pt")
    (out / "result.json").write_text(json.dumps(dict(
        name=name, config=cfg, parameters=size, shapes=len(train_on), steps=step, minutes=round(trained / 60, 1),
        split="v2-family-v1", fingerprint=FINGERPRINT, torch=str(torch.__version__), history=history, final=final), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--until", default="11:50", help="stop at this clock time (24 h)")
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
    for folder in sorted(OUT.iterdir()):
        if (folder / "model.pt").exists() and (folder / "result.json").exists() and not (folder / "latency.json").exists():
            latency(folder, data)
    while datetime.now() < deadline and not (OUT / "STOP").exists():
        if (OUT / "RESTART").exists():
            (OUT / "RESTART").unlink()
            print("Restarting with the newest code.", flush=True)
            return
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
            latency(OUT / name, data)
            try:
                put_viewer_beside_models()
                print(f"   {name} is in the viewer: {ship(OUT / name / 'model.pt')[0][0]}", flush=True)
            except Exception as problem:                     # the model itself is safe on disk
                print(f"   {name} could not be shipped to the viewer: {problem}", flush=True)
        except Skip as skip:
            (OUT / name / "error.txt").write_text(str(skip))
            print(f"   {name} {skip}", flush=True)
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
