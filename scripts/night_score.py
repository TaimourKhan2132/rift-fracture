"""Turn network outputs into pieces in two steps, plus the averages and intervals every report uses.

Step 1 draws the hole: every cell cut off from the standing part by likely breaks is loose.
Step 2 groups the loose cells: join the two groups with the strongest average bond, again and
again, until no bond beats the limit. One weak link can no longer glue two pieces together,
and one false break can no longer cut a piece in two.

The two cutoffs are chosen on training families hidden from the model, never on slabs
(final_score.py choose). final_score.py scores models with them.
"""
import numpy as np

from fracture_metrics import fragments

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


def hole(links, odds, volume, cut):
    """Loose cells per hit, from the log-odds that each link breaks. `cut` is a probability."""
    return fragments(links, odds > np.log(cut / (1 - cut)), volume) != 0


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
