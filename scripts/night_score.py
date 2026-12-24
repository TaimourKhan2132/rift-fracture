"""Turn network outputs into pieces in two steps, and score saved night models with it.

Step 1 draws the outline of the hole. Two ways: the body head says which cells are loose
("body"), or every cell cut off from the main body by likely breaks is loose ("link").
Step 2 groups the loose cells: join the two groups with the strongest average bond, again and
again, until no bond beats the limit. One weak link can no longer glue two pieces together,
and one false break can no longer cut a piece in two.

Choose the two cutoffs on training families hidden from the model, never on slabs:
    python scripts/night_score.py choose outputs/night/h_*_b06
Then score slabs once with the chosen numbers:
    python scripts/night_score.py score outputs/night/b08_rule_nodir_body_geo_pool --outline body --cut .35 --join .5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import ui
from audit_v2 import ROOT
from fracture_metrics import fragments, scores
from night_model import NightModel
from night_train import Data
from validate_rules import radius_groups

OUTLINES = [("body", c) for c in (.25, .3, .35, .4, .45)] + [("link", c) for c in (.08, .12, .16, .2, .25, .3)]
JOIN = (0., .25, .5, .75, 1.)
KEYS = ("ari", "iou", "count_error", "tp", "fp", "fn", "pieces")


def group_loose(links, loose, hold, area, limits):
    """Average-linkage grouping of one hit's loose cells. Returns a broken mask per limit.

    `limits` must fall from strict to lenient: grouping continues from one limit to the next.
    """
    u, v = links.T
    inside = np.flatnonzero(loose[u] & loose[v])
    group = np.arange(len(loose))
    bonds = {}                                         # group -> {neighbour: [score x area, area]}
    for e in inside:
        bond = [hold[e] * area[e], area[e]]            # shared by both ends
        bonds.setdefault(int(u[e]), {})[int(v[e])] = bond
        bonds.setdefault(int(v[e]), {})[int(u[e])] = bond
    result = []
    for limit in limits:
        while True:
            best, pair = limit, None
            for a, near in bonds.items():
                for b, (s, w) in near.items():
                    if a < b and s / w > best:
                        best, pair = s / w, (a, b)
            if pair is None:
                break
            a, b = pair
            group[group == b] = a
            for c, bond in bonds.pop(b).items():
                if c == a:
                    continue
                del bonds[c][b]
                if c in bonds[a]:
                    bonds[a][c][0] += bond[0]
                    bonds[a][c][1] += bond[1]
                else:
                    bonds[a][c] = bonds[c][a] = bond
            del bonds[a][b]
        result.append((loose[u] != loose[v]) | (loose[u] & loose[v] & (group[u] != group[v])))
    return result


def outline(kind, cut, links, link, body, volume):
    """Loose cells per hit. Both cutoffs are probabilities."""
    edge = np.log(cut / (1 - cut))
    return body > edge if kind == "body" else fragments(links, link > edge, volume) != 0


def load_model(folder):
    saved = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=True)
    model = NightModel(saved["config"])
    model.load_state_dict(saved["model"])
    return model.eval()


@torch.inference_mode()
def outputs(models, data, k):
    """Break log-odds per link and loose log-odds per cell, averaged over the given models."""
    index = torch.tensor([int(k)])
    hits, strength, _ = data.impacts(index, torch.arange(300)[None])
    link, body = 0., 0.
    for m in models:
        g = data.graph(index, m.cfg["attention"])
        parts = [m(g, h, s) for h, s in zip(hits.split(100, 1), strength.split(100, 1))]
        # Training with weight w multiplies the odds of "broken" by w. Take that back out.
        link = link + torch.cat([p["link"][0] for p in parts]).numpy() - np.log(m.cfg["pos_weight"])
        body = body + torch.cat([p["body"][0] for p in parts]).numpy()
    return link / len(models), body / len(models)


def per_shape(models, data, which, outlines, joins, run, name):
    """Sum of every metric per shape: {setting: array (shapes, metrics)}, plus the radius rule."""
    joins = sorted(joins, reverse=True)
    table = {}
    for k in run.track(which, name):
        n = int(data.mask[k].sum())
        links = data.links[k, :n].numpy()
        area, volume = data.area[k, :n].numpy().astype(float), data.volume[k].numpy().astype(float)
        truth = data.frag[k].numpy().astype(np.int64)

        def add(setting, broken):
            pred = fragments(links, broken, volume)
            s = scores(truth, pred, links, volume)
            s["pieces"] = pred.max(axis=1) + 1
            table.setdefault(setting, []).append([float(s[key].sum()) for key in KEYS])
        zone = radius_groups(data.xyz[k].numpy(), volume, data.hits[k].numpy(), data.strength[k].numpy())
        add("rule", zone[:, links[:, 0]] != zone[:, links[:, 1]])
        link, body = outputs(models, data, k)
        for kind, cut in outlines:
            loose = outline(kind, cut, links, link, body, volume)
            rows = [group_loose(links, loose[c], -link[c], area, joins) for c in range(300)]
            for j, limit in enumerate(joins):
                add((kind, cut, limit), np.stack([r[j] for r in rows]))
    return {key: np.array(rows) for key, rows in table.items()}


def means(t):
    """t: (shapes, metrics) sums over 300 hits each."""
    s = t.sum(0)
    n = 300 * len(t)
    tp, fp, fn = s[3:6]
    return dict(ari=s[0]/n, iou=s[1]/n, f1=2*tp/(2*tp+fp+fn), count_mae=s[2]/n, pieces=s[6]/n)


def interval(ours, rule, rounds=2000):
    """95% interval of (ours - rule), resampling whole shapes: hits on one shape are not independent."""
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(rounds):
        pick = rng.integers(len(ours), size=len(ours))
        a, b = means(ours[pick]), means(rule[pick])
        diffs.append([a[k] - b[k] for k in ("ari", "iou", "f1", "count_mae")])
    return np.percentile(diffs, [2.5, 97.5], axis=0).T.round(4).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("choose", "score"))
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--outline", choices=("body", "link"))
    parser.add_argument("--cut", type=float)
    parser.add_argument("--join", type=float)
    parser.add_argument("--every", type=int, default=1, help="use every Nth shape")
    parser.add_argument("--together", action="store_true", help="score: average the models into one")
    parser.add_argument("--holdout", action="store_true", help="score: on each model's hidden training family")
    parser.add_argument("--out", default="night_score")
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = ROOT / "outputs" / args.out
    out.mkdir(parents=True, exist_ok=True)
    report, rows = {}, []
    with ui.Run(f"RIFT night score: {args.mode}", out, steps=2) as run:
        with run.step("Load shapes"):
            data = Data("cpu")
        with run.step("Score"):
            jobs = [args.models] if args.together else [[m] for m in args.models]
            collected = {}
            for folders in jobs:
                models = [load_model(f) for f in folders]
                if any(m.cfg["elastic"] for m in models):
                    data.add_stiffness()
                name = "+".join(f.name for f in folders)
                if args.mode == "choose" or args.holdout:
                    which = np.flatnonzero(data.is_train & (data.family == models[0].cfg["holdout"]))
                    if not len(which):
                        raise SystemExit(f"{name} was trained on every training family")
                else:
                    which = np.flatnonzero(~data.is_train)
                which = which[::args.every]
                outlines, joins = (OUTLINES, JOIN) if args.mode == "choose" else ([(args.outline, args.cut)], [args.join])
                table = per_shape(models, data, which, outlines, joins, run, name)
                for key, t in table.items():
                    collected.setdefault(str(key), []).append(means(t))
                    if args.mode == "score":
                        m = means(t)
                        label = "Radius rule" if key == "rule" else name
                        rows.append([label] + [f"{m[q]:.4f}" for q in ("ari", "iou", "f1", "count_mae", "pieces")])
                        report.setdefault(name, {})[str(key)] = m
                if args.mode == "score":
                    ours = next(t for key, t in table.items() if key != "rule")
                    report[name]["interval_vs_rule"] = interval(ours, table["rule"])
                    run.note(f"{name}: 95% intervals of the difference (ARI, IoU, F1, count MAE): "
                             f"{report[name]['interval_vs_rule']}")
            if args.mode == "choose":
                # Rule: the outline with the best ARI, then, among join limits
                # that keep F1 within 0.01 of the best, the one with the smallest piece-count error.
                # Average over families, so a family with many shapes does not decide alone.
                for key, parts in collected.items():
                    m = {q: float(np.mean([p[q] for p in parts])) for q in parts[0]}
                    report[key] = dict(mean=m, families=parts)
                    rows.append([key] + [f"{m[q]:.4f}" for q in ("ari", "iou", "f1", "count_mae", "pieces")])
                mean = {(o, j): report[str((*o, j))]["mean"] for o in OUTLINES for j in JOIN}
                best = max(OUTLINES, key=lambda o: max(mean[o, j]["ari"] for j in JOIN))
                top = max(mean[best, j]["f1"] for j in JOIN)
                limit = min((j for j in JOIN if mean[best, j]["f1"] >= top - .01), key=lambda j: mean[best, j]["count_mae"])
                report["chosen"] = dict(outline=best, join=limit)
                run.note(f"Chosen on hidden training families: --outline {best[0]} --cut {best[1]} --join {limit}")
        (out / f"{args.mode}.json").write_text(json.dumps(report, indent=1))
        columns = ["Setting", "ARI", "IoU", "F1", "Count MAE", "Pieces"]
        run.table(args.mode, columns, rows)
        run.log_markdown("\n".join("| " + " | ".join(r) + " |" for r in [columns, ["---"] * 6] + rows))


if __name__ == "__main__":
    main()
