"""Night experiments: one configurable link model, and every score computed on the GPU.

Tensors carry two leading axes: B shapes, and C impacts on each of those shapes.
N = 256 cells, L = the longest link list in the batch (shorter ones are padded and masked).
Every layer is a matrix multiply on a dense adjacency matrix, as decision D4 requires.
"""
import torch
from torch import nn
from torch.nn import functional as F

# Every setting an experiment may change. Anything else in a job is refused.
DEFAULTS = dict(
    seed=2026, passes=12, width=24, depth=4, lr=.002, pos_weight=1.,
    shapes=16, cases=25,      # one step = shapes x cases impacts, mixed across families
    direction="raw",          # offset to the hit: "raw", "aug" (random 90-degree turns), "none"
    rule=False,               # tell each cell where the radius rule would put it
    geo=False,                # how exposed each cell is, from its links
    elastic=False,            # how a push at the hit spreads through the cell graph (crude physics)
    relative=False,           # measure every length in cell widths, never in absolute units
    pool=False,               # a whole-object summary added after every layer
    attention=False,          # every cell looks at every other cell, not only neighbours
    body=0.,                  # weight of a second head: is this cell knocked loose?
    pair=0.,                  # weight of a grouping loss on all pairs of cells
    ema=0.,                   # score a running average of the weights (0 = off)
    dropout=0., holdout="",   # holdout: leave one TRAINING family out and score it as well
)


def rule_position(distance, volume, strength):
    """Where the radius rule ranks each cell: share of volume nearer the hit, over strength.

    Below 1 the rule breaks the cell off, above 1 it leaves it. This is known before any
    prediction and means the same thing on a wall, a pillar or a slab.
    """
    order = distance.argsort(dim=-1)
    share = (volume / volume.sum(-1, keepdim=True))[:, None].expand_as(distance)
    ordered = share.gather(-1, order)
    middle = ordered.cumsum(-1) - ordered / 2
    q = torch.empty_like(distance).scatter_(-1, order, middle)
    ratio = (q / strength[..., None]).clamp_min(1e-4).log().clamp(-3, 3)
    return torch.stack((q, ratio / 3, torch.sigmoid(-4 * ratio)), dim=-1)


def stiffness(xyz, volume, links, area, mask, alphas=(.3, .1, .03), modes=12):
    """Per-shape spring model of the cell graph. Needs one 256 x 256 solve per shape, about 20 ms.

    Every link is a spring: stiff if its shared face is large and its cells are close. The
    teacher solves a far finer version of the same kind of problem.
    Returns spread (B,3,N,N): row i says how a push on cell i spreads, over 3 ranges.
            weak   (B,L): how much the object's slowest bending patterns pull this link apart.
    """
    b, n = volume.shape
    out_spread, out_weak = [], []
    for k in range(b):
        l, m = links[k][mask[k]], int(mask[k].sum())
        u, v = l.T
        w = area[k][mask[k]] / (xyz[k][u] - xyz[k][v]).norm(dim=-1)
        lap = torch.zeros(n, n, dtype=torch.float64, device=xyz.device)
        lap[u, v] = lap[v, u] = -w.double()
        lap -= torch.diag(lap.sum(1))
        lap /= lap.diagonal().mean()
        eye = torch.eye(n, dtype=torch.float64, device=xyz.device)
        # (L + aI)^-1 times a has rows that sum to one: small a = the push travels further.
        out_spread.append(torch.stack([a * torch.linalg.inv(lap + a * eye) for a in alphas]).float())
        value, vector = torch.linalg.eigh(lap)
        pull = ((vector[u, 1:modes + 1] - vector[v, 1:modes + 1]).square() / value[1:modes + 1]).sum(1)
        weak = torch.zeros(links.shape[1], device=xyz.device)
        weak[mask[k]] = (pull / pull.mean()).float()
        out_weak.append(weak)
    return torch.stack(out_spread), torch.stack(out_weak)


def push_response(spread, distance, cell_width):
    """Log of the pushed amount reaching each cell. Only matrix multiplies at impact time."""
    at = torch.softmax(-2 * (distance / cell_width).square(), dim=-1)      # B C N: which cells are hit
    reach = torch.einsum("bcn,bknm->bckm", at, spread)                     # B C K N
    return (reach * distance.shape[-1]).clamp_min(1e-4).log().permute(0, 1, 3, 2) / 4


def random_turns(batch, device):
    """Random 90-degree turns and mirrors: a wall and a slab differ mostly by such a turn."""
    turn = torch.zeros(batch, 3, 3, device=device)
    axes = torch.rand(batch, 3, device=device).argsort(-1)
    sign = torch.randint(0, 2, (batch, 3), device=device) * 2. - 1
    return turn.scatter_(2, axes[..., None], sign[..., None])


class Attention(nn.Module):
    """Dense self-attention with a learned penalty on distance between cells."""
    def __init__(self, width, heads=4):
        super().__init__()
        self.heads, self.q, self.out = heads, nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.scale = nn.Parameter(torch.linspace(0, 2, heads))

    def forward(self, x, gap):
        b, c, n, f = x.shape
        q, k, v = self.q(x).reshape(b * c, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        bias = -self.scale.abs()[None, :, None, None] * gap[:, None]
        bias = bias.repeat_interleave(c, 0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(y.transpose(1, 2).reshape(b, c, n, f))


class NightModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg = dict(DEFAULTS, **cfg)   # older checkpoints lack newer settings
        w = cfg["width"]
        cell = 4 - cfg["relative"] + 3 * (cfg["direction"] != "none") + 3 * cfg["rule"] + 2 * cfg["geo"] + 3 * cfg["elastic"]
        self.encode = nn.Linear(cell, w)
        self.layers = nn.ModuleList(nn.Linear((3 if cfg["pool"] else 2) * w, w)
                                    for _ in range(cfg["depth"]))
        self.attend = nn.ModuleList(Attention(w) for _ in range(cfg["depth"])) if cfg["attention"] else None
        self.norms = nn.ModuleList(nn.LayerNorm(w) for _ in range(cfg["depth"])) if cfg["attention"] else None
        self.drop = nn.Dropout(cfg["dropout"])
        self.head = nn.Sequential(nn.Linear(2 * w + 5 - cfg["relative"] + 6 * cfg["rule"] + 7 * cfg["elastic"], 48), nn.ReLU(),
                                  nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
        self.body = nn.Sequential(nn.Linear(w, 32), nn.ReLU(), nn.Linear(32, 1)) if cfg["body"] else None
        self.embed = nn.Linear(w, 8) if cfg["pair"] else None

    def forward(self, g, hits, strength, turn=None):
        """g: xyz (B,N,3), volume (B,N), adj (B,N,N), links (B,L,2), area (B,L), mask (B,L)."""
        cfg = self.cfg
        b, c = strength.shape
        n = g["xyz"].shape[1]
        rel = g["xyz"][:, None] - hits[:, :, None]                       # B C N 3
        distance = rel.norm(dim=-1)
        volume = g["volume"]
        cell_width = volume.mean(-1).pow(1 / 3)[:, None, None]
        power = (strength / .12)[..., None].expand(b, c, n)
        size = (volume / volume.mean(-1, keepdim=True))[:, None].expand(b, c, n)
        near = distance / cell_width / 10
        parts = [torch.stack((size, near, power) if cfg["relative"] else (size, distance, near, power), dim=-1)]
        if cfg["direction"] != "none":
            parts.append(rel if turn is None else rel @ turn[:, None])
        if cfg["rule"]:
            rank = rule_position(distance, volume, strength)
            parts.append(rank)
        if cfg["elastic"]:
            response = push_response(g["spread"], distance, cell_width)
            parts.append(response)
        if cfg["geo"]:
            parts.append(g["geo"][:, None].expand(b, c, n, 2))
        x = self.encode(torch.cat(parts, dim=-1)).relu()

        def neighbours(x):
            # Fold the impacts into the feature axis so each shape needs one multiply.
            flat = x.permute(0, 2, 1, 3).reshape(b, n, -1)
            return (g["adj"] @ flat).reshape(b, n, c, -1).permute(0, 2, 1, 3)

        for k, layer in enumerate(self.layers):
            seen = [x, neighbours(x)]
            if cfg["pool"]:
                share = (volume / volume.sum(-1, keepdim=True))[:, None, :, None]
                seen.append((x * share).sum(2, keepdim=True).expand_as(x))
            x = x + self.drop(layer(torch.cat(seen, dim=-1)).relu())
            if self.attend is not None:
                x = x + self.attend[k](self.norms[k](x), g["gap"])

        u, v = g["links"].unbind(-1)                                      # B L

        def ends(values):
            """Values at both ends of every link: (B,C,N,F) -> two of (B,C,L,F)."""
            f = values.shape[-1]
            return [values.gather(2, e[:, None, :, None].expand(b, c, -1, f)) for e in (u, v)]

        a, z = ends(x)
        pu, pv = [g["xyz"].gather(1, e[..., None].expand(-1, -1, 3)) for e in (u, v)]
        radius = ((pu + pv)[:, None] / 2 - hits[:, :, None]).norm(dim=-1)  # B C L
        links = radius.shape[-1]
        area = g["area"] / g["area_mean"][:, None]
        length = (pu - pv).norm(dim=-1)
        length = length / cell_width[:, :, 0] if cfg["relative"] else length * 10
        geom = torch.stack((area, length), dim=-1)[:, None].expand(b, c, links, 2)
        # Sums and absolute differences: swapping a link's ends cannot change the answer.
        push = (strength / .12)[..., None].expand_as(radius)
        reach = (radius / cell_width / 5, push) if cfg["relative"] else (radius, radius / cell_width, push)
        parts = [(a + z) / 2, (a - z).abs(), geom, torch.stack(reach, -1)]
        if cfg["rule"]:
            ra, rz = ends(rank)
            parts += [(ra + rz) / 2, (ra - rz).abs()]
        if cfg["elastic"]:
            # The teacher breaks a link when its two sides move apart: compare the two ends.
            ea, ez = ends(response)
            weak = g["weak"].clamp_min(1e-3).log()[:, None, :, None].expand(b, c, links, 1) / 3
            parts += [(ea + ez) / 2, (ea - ez).abs(), weak]
        out = dict(link=self.head(torch.cat(parts, dim=-1)).squeeze(-1))
        if self.body is not None:
            out["body"] = self.body(x).squeeze(-1)
        if self.embed is not None:
            out["embed"] = self.embed(x)
        return out


def pair_logit(e1, e2):
    """Two cells belong together when their embeddings are close."""
    return 2 - (e1 - e2).square().sum(-1)


def loss_terms(cfg, out, g, frag):
    """frag: the teacher's fragment of every cell (B,C,N), 0 = the main body."""
    b, c, n = frag.shape
    u, v = (e[:, None].expand(b, c, -1) for e in g["links"].unbind(-1))
    target = (frag.gather(2, u) != frag.gather(2, v)).float()
    mask = g["mask"][:, None].expand_as(target).float()
    raw = F.binary_cross_entropy_with_logits(out["link"], target, reduction="none",
                                             pos_weight=torch.tensor(cfg["pos_weight"], device=target.device))
    loss = (raw * mask).sum() / mask.sum()
    if cfg["body"]:
        loss = loss + cfg["body"] * F.binary_cross_entropy_with_logits(out["body"], (frag > 0).float())
    if cfg["pair"]:
        e = out["embed"].flatten(0, 1)
        gap = torch.cdist(e, e).square()
        same = (frag[..., None] == frag[..., None, :]).flatten(0, 1).float()
        loss = loss + cfg["pair"] * F.binary_cross_entropy_with_logits(2 - gap, same)
    return loss


# ---------------------------------------------------------------- scoring, same numbers as fracture_metrics.py

def components(links, mask, broken, n):
    """Lowest cell index in each connected group of cells. links (K,L,2), broken (K,L)."""
    k = len(broken)
    hold = mask & ~broken
    u, v = links.unbind(-1)
    label = torch.arange(n, device=links.device).expand(k, n).contiguous()
    while True:
        low = torch.minimum(label.gather(1, u), label.gather(1, v))
        low = torch.where(hold, low, n)                     # n never wins a minimum
        new = label.scatter_reduce(1, u, low, "amin").scatter_reduce(1, v, low, "amin")
        new = new.gather(1, new)                            # follow the pointer one step
        if torch.equal(new, label):
            return label
        label = new


def score(links, mask, broken, volume, frag):
    """Per-case sums of ARI, IoU, count error, link hits. All inputs have K rows."""
    k, n = frag.shape
    label = components(links, mask, broken, n)
    size = torch.zeros(k, n, dtype=torch.float64, device=frag.device).scatter_add_(1, label, volume.double())
    off = label != size.argmax(1, keepdim=True)
    true_off = frag != 0
    count = (label == torch.arange(n, device=frag.device)).sum(1)

    def pairs(same):
        return (same.sum((1, 2)).double() - n) / 2
    same_t = frag[:, :, None] == frag[:, None]
    same_p = label[:, :, None] == label[:, None]
    a, p, both = pairs(same_t), pairs(same_p), pairs(same_t & same_p)
    expected = a * p / (n * (n - 1) / 2)
    scale = (a + p) / 2 - expected
    ari = torch.where(scale != 0, (both - expected) / torch.where(scale != 0, scale, 1.), 1.)
    union = ((off | true_off) * volume.double()).sum(1)
    overlap = ((off & true_off) * volume.double()).sum(1)
    iou = torch.where(union > 0, overlap / union.clamp_min(1e-30), 1.)
    u, v = links.unbind(-1)
    guess = (label.gather(1, u) != label.gather(1, v)) & mask
    actual = (frag.gather(1, u) != frag.gather(1, v)) & mask
    return dict(ari=ari, iou=iou, count_error=(count - frag.amax(1) - 1).abs().double(), pieces=count.double(),
                tp=(guess & actual).sum(1).double(), fp=(guess & ~actual).sum(1).double(),
                fn=(~guess & actual).sum(1).double())


def decodings(out, links):
    """Ways to turn network outputs into broken links. Fixed in advance, all reported."""
    u, v = links.unbind(-1)
    p = out["link"].sigmoid()
    ways = {f"link@{t}": p > t for t in (.3, .4, .5, .6)}
    if "body" in out:
        for tb in (.4, .5):
            off = out["body"].sigmoid() > tb
            a, b = off.gather(1, u), off.gather(1, v)
            for t in (.3, .5):
                # The body head draws the outline of the hole, the link head splits what fell out.
                ways[f"body@{tb}+link@{t}"] = (a != b) | (a & b & (p > t))
    if "embed" in out:
        e = out["embed"]
        ends = [e.gather(1, i[..., None].expand(-1, -1, e.shape[-1])) for i in (u, v)]
        ways["pair"] = pair_logit(*ends) < 0
    return ways
