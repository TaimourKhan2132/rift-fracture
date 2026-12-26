"""Score trained models with the finished decoder, and measure how far they are from the best possible score.

    python scripts/final_score.py models p1_28k p2_128k [--family slab]
        Every shape of one family against the stored labels, with the radius rule beside it and 95% intervals
        (whole shapes are resampled). For a training family, use a model that never trained on it (h_<family>_...).

    python scripts/final_score.py choose h_wall h_pround ... --every 10
        Picks the decoder's join limit on the training family each model never saw. Never use slabs for this.

    python scripts/final_score.py ceiling p2_128k [--runs 4]
        The teacher gives a different break when the same shape is cut into other triangles (made by night_cpu.py).
        This asks: how well does one teacher run predict another? How well does the average of several?
        And how do RIFT and the radius rule score against that steadier average?
"""
import argparse
import json
import re
from collections import defaultdict

import numpy as np
import torch

from audit_v2 import ROOT
from big_model import load
from fracture_metrics import fragments, scores
from night_score import KEYS, group_loose, hole, interval, means
from night_train import Data
from ship_model import DECODE
from validate_rules import radius_groups

JOINS = (.25, 0., -.25, -.5)
NIGHT = ROOT / "outputs/night"


class Shape:
    """Everything needed to decode and score one shape's 300 cases."""
    def __init__(self, data, k):
        n = int(data.mask[k].sum())
        self.data, self.k = data, k
        self.links, self.area = data.links[k, :n].numpy(), data.area[k, :n].numpy().astype(float)
        self.volume, self.strength = data.volume[k].numpy().astype(float), data.strength[k].numpy()
        self.labels = self.clean(data.frag[k].numpy().astype(np.int64))

    def clean(self, frag):
        """Renumber so that 0 is the standing part."""
        u, v = self.links.T
        return fragments(self.links, frag[:, u] != frag[:, v], self.volume)

    def rule(self):
        return self.clean(radius_groups(self.data.xyz[self.k].numpy(), self.volume, self.data.hits[self.k].numpy(), self.strength))

    def group(self, loose, hold, join):
        broken = np.stack([group_loose(self.links, loose[c], hold[c], self.area, [join])[0] for c in range(len(loose))])
        return fragments(self.links, broken, self.volume)

    @torch.inference_mode()
    def odds(self, net):
        """Log-odds that each link breaks. Training with weight w multiplied them by w: take that back out."""
        k = torch.tensor([self.k])
        g, odds = self.data.graph(k), []
        for part in torch.arange(300)[None].split(50, 1):
            hits, strength, _ = self.data.impacts(k, part, g)
            odds.append(net(g, hits, strength)["link"][0])
        return (torch.cat(odds) - np.log(net.cfg["pos_weight"])).numpy().astype(float)

    def model(self, net, join=DECODE["join"]):
        odds = self.odds(net)
        return self.group(hole(self.links, odds, self.volume, DECODE["cut"]), -odds, join)

    def average(self, runs):
        """The typical break of several teacher runs. Hole: the cells that are loose most often, as many as the
        strength asks for on average over the hits. Inside it: links that broke in most runs separate pieces."""
        u, v = self.links.T
        often = np.mean([r != 0 for r in runs], 0)
        near, touching = np.zeros_like(often), np.zeros(len(self.volume))
        for a, b in ((u, v), (v, u)):                    # neighbours settle ties
            np.add.at(near.T, a, (often[:, b] * self.area).T)
            np.add.at(touching, a, self.area)
        score, loose = often + .3 * near / touching, np.zeros(often.shape, bool)
        cuts = np.linspace(.05, 1.25, 49)
        share = np.stack([((score >= c) * self.volume).sum(1) for c in cuts]) / self.volume.sum()
        for level, strength in enumerate(self.strength):
            cases = np.arange(level, 300, 6)
            loose[cases] = score[cases] >= cuts[np.argmin(abs(share[:, cases].mean(1) - strength))]
        broke = np.clip(np.mean([r[:, u] != r[:, v] for r in runs], 0), .05, .95)
        return self.group(loose, np.log((1 - broke) / broke), 0.)

    def score(self, truth, pred):
        s = scores(truth, pred, self.links, self.volume)
        s["pieces"] = pred.max(axis=1) + 1
        return [float(s[key].sum()) for key in KEYS]


def show(name, m, more=""):
    print(f"{name:42s} ARI {m['ari']:.4f}  IoU {m['iou']:.4f}  F1 {m['f1']:.4f}  count MAE {m['count_mae']:.2f}  pieces {m['pieces']:.1f}{more}", flush=True)


def choose(nets, every):
    data, table, teacher = Data("cpu"), defaultdict(list), []
    for m, net in nets.items():
        if not net.cfg["holdout"]:
            raise SystemExit(f"{m} was trained on every training family")
        rows = defaultdict(list)
        for k in [k for k in range(len(data.ids)) if data.family[k] == net.cfg["holdout"]][::every]:
            s = Shape(data, k)
            odds, truth = s.odds(net), s.labels
            loose = hole(s.links, odds, s.volume, DECODE["cut"])
            teacher.append((truth.max(1) + 1).mean())
            for join in JOINS:
                rows[join].append(s.score(truth, s.group(loose, -odds, join)))
        for join in JOINS:
            table[join].append(means(np.array(rows[join])))
    print(f"Average over the hidden families. The teacher makes {np.mean(teacher):.1f} pieces on these shapes.")
    for join in JOINS:
        show(f"join limit {join}", {q: np.mean([t[q] for t in table[join]]) for q in table[join][0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("models", "choose", "ceiling"))
    parser.add_argument("models", nargs="+", help="folder names in outputs/night")
    parser.add_argument("--family", default="slab")
    parser.add_argument("--every", type=int, default=1, help="use every n-th shape")
    parser.add_argument("--runs", type=int, default=4, help="extra teacher runs a shape must have (ceiling)")
    args = parser.parse_args()
    nets = {m: load(NIGHT / m / "model.pt") for m in args.models}
    if args.mode == "choose":
        return choose(nets, args.every)
    for m, net in nets.items():
        if args.family != "slab" and net.cfg["holdout"] != args.family:
            print(f"WARNING: {m} trained on this family. Its score here is not a fair one.")
    data = Data("cpu")
    table, report = defaultdict(list), {}
    chosen = [k for k in range(len(data.ids)) if data.family[k] == args.family][::args.every]
    if args.mode == "models":
        for k in chosen:
            s = Shape(data, k)
            table["radius rule"].append(s.score(s.labels, s.rule()))
            for m, net in nets.items():
                table[m].append(s.score(s.labels, s.model(net)))
    else:
        runs = defaultdict(dict)
        for f in (NIGHT / "teacher_twice").glob("*_v*.npz"):
            i, v = map(int, re.findall(r"(\d+)_v(\d+)", f.name)[0])
            if 0 < v < 100:                              # 0 repeats the stored run, 100 and up are finer teachers
                runs[i][v] = f
        for k in chosen:
            files = runs[int(data.ids[k])]
            if len(files) < args.runs:
                continue
            s = Shape(data, k)
            all_runs = [s.labels] + [s.clean(np.load(files[v])["cell_fragment"].reshape(300, -1).astype(np.int64)) for v in sorted(files)[:args.runs]]
            ours = {"radius rule": s.rule(), **{m: s.model(net) for m, net in nets.items()}}
            for left_out in range(min(3, len(all_runs))):
                truth, rest = all_runs[left_out], [r for i, r in enumerate(all_runs) if i != left_out]
                table["one teacher run vs another"].append(s.score(truth, rest[0]))
                for m in (2, 4, 6, 8):
                    if m <= len(rest):
                        table[f"average of {m} runs vs another"].append(s.score(truth, s.average(rest[:m])))
                for name, pred in ours.items():
                    table[f"{name} vs one run"].append(s.score(truth, pred))
            typical = s.average(all_runs)
            for name, pred in ours.items():
                table[f"{name} vs average of {len(all_runs)}"].append(s.score(typical, pred))
    table = {name: np.array(rows) for name, rows in table.items()}
    print(f"{args.family}: {len(next(iter(table.values())))} rows of 300 hits")
    for name, rows in table.items():
        report[name] = means(rows)
        more = ""
        if args.mode == "models" and name != "radius rule":
            report[name]["minus_rule_95"] = interval(rows, table["radius rule"])
            low, high = report[name]["minus_rule_95"][0]
            more = f"  ARI above the rule: {low:+.3f} to {high:+.3f}"
        show(name, report[name], more)
    out = NIGHT / f"final_{args.mode}_{args.family}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **report}, indent=1))


if __name__ == "__main__":
    main()
