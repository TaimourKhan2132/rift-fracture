"""Would a teacher with more fracture modes be a better teacher? Uses the runs made by night_cpu.py.

    python scripts/mode_pilot.py compare p2_128k
        Per family: how well two teacher runs on different triangles agree at 20, 40 and 80 modes,
        and how RIFT and the radius rule score against each.

    python scripts/mode_pilot.py train d_28k_from_1m8 --labels 40 [--passes 5]
        Fine-tune a trained model on the training shapes that have 40-mode labels, then score it on slabs relabelled
        with 40 modes. --labels 20 is the control: the same shapes and steps with their old labels.

Runs 1, 2 use 20 modes; 201, 202 use 40; 401, 402 use 80; 200 is 40 modes on the original triangles.
"""
import argparse
import copy
import math
import re
from collections import defaultdict
from itertools import combinations_with_replacement, product

import numpy as np
import torch

from big_model import load, loss_terms
from final_score import NIGHT, Shape, show
from night_score import means
from night_train import Data

RUNS = {20: (1, 2), 40: (201, 202), 80: (401, 402)}


class Runs:
    def __init__(self):
        self.data, self.files = Data("cpu"), defaultdict(dict)
        self.index = {int(i): k for k, i in enumerate(self.data.ids)}
        for f in (NIGHT / "teacher_twice").glob("*_v*.npz"):
            i, v = map(int, re.findall(r"(\d+)_v(\d+)", f.name)[0])
            self.files[i][v] = f

    def shape(self, i):
        return Shape(self.data, self.index[i])

    def labels(self, i, v):
        return self.shape(i).clean(np.load(self.files[i][v])["cell_fragment"].reshape(300, -1).astype(np.int64))

    def having(self, family, modes):
        return [i for i in sorted(self.files) if self.data.family[self.index[i]] == family
                and all(v in self.files[i] for m in modes for v in RUNS[m])]


def compare(runs, net, name):
    for family in ("slab", "wall", "l_corner", "pillar_square", "pillar_round"):
        modes = [20, 40, 80] if runs.having(family, [20, 40, 80]) else [20, 40]
        ids, table = runs.having(family, modes), defaultdict(list)
        print(f"{family}: {len(ids)} shapes")
        for i in ids:
            s, truth = runs.shape(i), {v: runs.labels(i, v) for m in modes for v in RUNS[m]}
            ours, rule = s.model(net), s.rule()
            for a, b in combinations_with_replacement(modes, 2):
                for x, y in [RUNS[a]] if a == b else product(RUNS[a], RUNS[b]):
                    table[f"{a} modes vs {b} modes"].append(s.score(truth[x], truth[y]))
            for m in modes:
                for v in RUNS[m]:
                    table[f"{name} vs {m} modes"].append(s.score(truth[v], ours))
                    table[f"radius rule vs {m} modes"].append(s.score(truth[v], rule))
        for row, values in table.items():
            show("  " + row, means(np.array(values)))


def on_slabs(runs, net, name, join):
    rows = []
    for i in runs.having("slab", [40]):
        s = runs.shape(i)
        pred = s.rule() if net is None else s.model(net, join)
        rows += [s.score(runs.labels(i, v), pred) for v in RUNS[40]]
    show(name, means(np.array(rows)))


def train(runs, net, labels, passes, rate=6e-4, shapes=4, cases=20):
    data = runs.data
    chosen = [(i, v) for i in sorted(runs.files) for v in sorted(runs.files[i])
              if 200 <= v < 300 and data.is_train[runs.index[i]]]
    index = np.array([runs.index[i] for i, _ in chosen])
    frags = torch.tensor(np.stack([runs.labels(i, v) if labels == 40 else runs.shape(i).labels for i, v in chosen]).astype(np.uint8))
    print(f"{len(chosen)} label sets of {len(set(index))} training shapes")
    average, opt = copy.deepcopy(net), torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.01)
    rng, step = np.random.default_rng(0), 0
    batches = math.ceil(len(chosen) / shapes)
    planned = passes * (300 // cases) * batches
    net.train()
    for epoch in range(passes):
        order, total = np.stack([rng.permutation(300) for _ in chosen]), 0.
        for part in range(300 // cases):
            for pick in np.array_split(rng.permutation(len(chosen)), batches):
                for group in opt.param_groups:
                    group["lr"] = rate * min(1, (step + 1) / 60) * (.02 + .98 * .5 * (1 + math.cos(math.pi * step / planned)))
                k, rows = torch.tensor(index[pick]), torch.tensor(order[pick, part * cases:(part + 1) * cases])
                g = data.graph(k)
                hits, strength, _ = data.impacts(k, rows, g)
                frag = frags[torch.tensor(pick)].gather(1, rows[..., None].expand(-1, -1, frags.shape[-1])).long()
                loss, _ = loss_terms(net.cfg, net(g, hits, strength), g, frag)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                step += 1
                total += loss.item()
                with torch.no_grad():
                    torch._foreach_lerp_(list(average.parameters()), list(net.parameters()), 1 - min(.995, (step + 1) / (step + 10)))
        print(f"  pass {epoch + 1} of {passes}: loss {total / (300 // cases * batches):.4f}", flush=True)
    return average.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("compare", "train"))
    parser.add_argument("model", help="folder name in outputs/night")
    parser.add_argument("--labels", type=int, choices=(20, 40), default=40)
    parser.add_argument("--passes", type=int, default=5)
    args = parser.parse_args()
    runs, net = Runs(), load(NIGHT / args.model / "model.pt")
    if args.mode == "compare":
        return compare(runs, net, args.model)
    print("Slabs relabelled with 40 modes:")
    on_slabs(runs, None, "radius rule", None)
    on_slabs(runs, net, f"{args.model} as it is", -.25)
    net = train(runs, net, args.labels, args.passes)
    for join in (-.25, -.5, -.75):
        on_slabs(runs, net, f"after {args.labels}-mode labels, join {join}", join)


if __name__ == "__main__":
    main()
