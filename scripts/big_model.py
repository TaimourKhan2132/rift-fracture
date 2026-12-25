"""RIFT v2 model: the impact physics as input, then as much network as we ask for.

Every block does three things to the cells: average over touching cells, look at all other cells
(attention, guided by distance and contact), and a small per-cell network. Only matrix multiplies,
softmax and layer norms, so decision D4 still holds. B shapes, C hits on each, N = 256 cells, L links.
"""
import torch
from torch import nn
from torch.nn import functional as F

from night_model import rule_position

DEFAULTS = dict(
    seed=2026, passes=4, minutes=45., lr=.002, decay=.01, pos_weight=5.,
    width=24, depth=4, heads=4, expand=2,   # size of the network
    physics=True,                            # give it the impact physics (impact_physics.py)
    body=1., ema=.999, dropout=0.,
    shapes=8, cases=12,
    holdout="",                              # hide one training family and score it too
    seen_test=False,                         # hide every 8th training shape and score those: "known family, new shape"
    fraction=1.,                             # share of the training shapes to use (learning curve)
    teach="", teach_weight=1.,               # copy the soft answers of another night model (distillation)
    start="", keep_layers="", keep_ffn=1.,   # begin from another model, dropping blocks or neurons (pruning)
)
CELL, LINK, PAIR = 9, 11, 3


class Block(nn.Module):
    def __init__(self, width, heads, inner, dropout):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.near = nn.Linear(width, width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.bias = nn.Linear(16, heads)
        self.up, self.down = nn.Linear(width, inner), nn.Linear(inner, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj, pair):
        b, c, n, w = x.shape
        y = self.norm1(x)
        q, k, v = self.qkv(y).reshape(b, c, n, 3, self.heads, -1).permute(3, 0, 1, 4, 2, 5)
        bias = self.bias(pair).permute(0, 3, 1, 2)[:, None]                 # B 1 H N N: same for all hits
        look = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.expand(b, c, -1, -1, -1))
        flat = y.permute(0, 2, 1, 3).reshape(b, n, c * w)
        touch = (adj @ flat).reshape(b, n, c, w).permute(0, 2, 1, 3)
        x = x + self.drop(self.out(look.transpose(2, 3).reshape(b, c, n, w)) + self.near(touch))
        return x + self.drop(self.down(F.gelu(self.up(self.norm2(x)))))


class BigModel(nn.Module):
    def __init__(self, cfg, inner=None):
        super().__init__()
        self.cfg = cfg = dict(DEFAULTS, **cfg)
        w, p = cfg["width"], cfg["physics"]
        inner = inner or [cfg["expand"] * w] * cfg["depth"]
        self.encode = nn.Linear(CELL + 3 * p, w)
        self.pair = nn.Sequential(nn.Linear(PAIR, 16), nn.GELU())
        self.blocks = nn.ModuleList(Block(w, cfg["heads"], i, cfg["dropout"]) for i in inner)
        self.last = nn.LayerNorm(w)
        h = max(48, w)
        self.head = nn.Sequential(nn.Linear(2 * w + LINK + 3 * p, h), nn.GELU(), nn.Linear(h, 32), nn.GELU(), nn.Linear(32, 1))
        self.body = nn.Sequential(nn.Linear(w, 32), nn.GELU(), nn.Linear(32, 1))

    def inputs(self, g, hits, strength):
        """All features as plain numbers, so the export can hand them over ready-made."""
        b, c = strength.shape
        n = g["xyz"].shape[1]
        volume = g["volume"]
        cw = volume.mean(-1).pow(1 / 3)[:, None, None]
        distance = (g["xyz"][:, None] - hits[:, :, None]).norm(dim=-1)
        power = (strength / .12)[..., None]
        size = (volume / volume.mean(-1, keepdim=True))[:, None].expand(b, c, n)
        rank = rule_position(distance, volume, strength)
        cell = [torch.stack((size, distance, distance / cw / 10, power.expand(b, c, n)), -1), rank,
                g["geo"][:, None].expand(b, c, n, 2)]
        u, v = g["links"].unbind(-1)
        at = lambda x, e: x.gather(2, e[:, None].expand(b, c, -1))
        pu, pv = (g["xyz"].gather(1, e[..., None].expand(-1, -1, 3)) for e in (u, v))
        radius = ((pu + pv)[:, None] / 2 - hits[:, :, None]).norm(dim=-1)
        l = radius.shape[-1]
        fixed = torch.stack((g["area"] / g["area_mean"][:, None], (pu - pv).norm(dim=-1) * 10), -1)
        ends = [rank.gather(2, e[:, None, :, None].expand(b, c, -1, 3)) for e in (u, v)]
        link = [fixed[:, None].expand(b, c, l, 2), torch.stack((radius, radius / cw, power.expand(b, c, l)), -1),
                (ends[0] + ends[1]) / 2, (ends[0] - ends[1]).abs()]
        if self.cfg["physics"]:
            r, sigma, loose = g["r"], g["sigma"][..., None], g["loose"].float()
            # Everything in units of the breaking threshold: above 0 the formula alone would break the link.
            level = lambda x: (x / sigma).clamp_min(1e-4).log().clamp(-6, 6) / 3
            cell.append(torch.stack((level(r), r / r.amax(-1, keepdim=True).clamp_min(1e-12), loose), -1))
            ru, rv = at(r, u), at(r, v)
            jump = (ru - rv).abs()
            link.append(torch.stack((level(jump), jump / (ru + rv).clamp_min(1e-12),
                                     (at(loose, u) - at(loose, v)).abs()), -1))
        gap = torch.cdist(g["xyz"], g["xyz"]) / cw
        pair = torch.stack((gap / 5, torch.exp(-gap), (g["adj"] > 0).float()), -1)
        return torch.cat(cell, -1), torch.cat(link, -1), pair

    def forward(self, g, hits, strength):
        with torch.no_grad(), torch.autocast(hits.device.type, enabled=False):
            cell, link, pair = self.inputs(g, hits, strength)
        b, c, n, _ = cell.shape
        x, pair = self.encode(cell), self.pair(pair)
        for block in self.blocks:
            x = block(x, g["adj"], pair)
        x = self.last(x)
        u, v = g["links"].unbind(-1)
        a, z = (x.gather(2, e[:, None, :, None].expand(b, c, -1, x.shape[-1])) for e in (u, v))
        joined = torch.cat(((a + z) / 2, (a - z).abs(), link), -1)
        return dict(link=self.head(joined).squeeze(-1).float(), body=self.body(x).squeeze(-1).float())


def loss_terms(cfg, out, g, frag, teacher=None):
    b, c, n = frag.shape
    u, v = (e[:, None].expand(b, c, -1) for e in g["links"].unbind(-1))
    target = (frag.gather(2, u) != frag.gather(2, v)).float()
    loose = (frag > 0).float()
    mask = g["mask"][:, None].expand_as(target).float()
    weight = torch.tensor(cfg["pos_weight"], device=target.device)

    def parts(link, body):
        raw = F.binary_cross_entropy_with_logits(out["link"], link, reduction="none", pos_weight=weight)
        return (raw * mask).sum() / mask.sum() + cfg["body"] * F.binary_cross_entropy_with_logits(out["body"], body)
    hard = parts(target, loose)
    if teacher is None:
        return hard, hard.detach()
    # The teacher's logits already contain its own pos_weight; take that out to get probabilities.
    soft = parts((teacher["link"] - weight.log()).sigmoid(), teacher["body"].sigmoid())
    t = cfg["teach_weight"]
    return (1 - t) * hard + t * soft, hard.detach()


def prune(state, cfg, keep_layers, keep_ffn):
    """Smaller copy of a trained model: chosen blocks, and the strongest neurons inside each."""
    kept = [int(k) for k in keep_layers.split(",")] if keep_layers else list(range(cfg["depth"]))
    new, inner = {k: v for k, v in state.items() if not k.startswith("blocks.")}, []
    for to, k in enumerate(kept):
        part = {key[len(f"blocks.{k}."):]: v for key, v in state.items() if key.startswith(f"blocks.{k}.")}
        # A neuron matters when both its input and its output weights are large.
        power = part["up.weight"].norm(dim=1) * part["down.weight"].norm(dim=0)
        best = power.argsort(descending=True)[:max(4, round(len(power) * keep_ffn))].sort().values
        part["up.weight"], part["up.bias"] = part["up.weight"][best], part["up.bias"][best]
        part["down.weight"] = part["down.weight"][:, best]
        inner.append(len(best))
        new.update({f"blocks.{to}.{key}": v for key, v in part.items()})
    return new, inner


def load(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = BigModel(saved["config"], saved["inner"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()


def decodings(out, links, pos_weight):
    """Fixed cutoffs, on probabilities with the training weight taken out."""
    u, v = links.unbind(-1)
    p = (out["link"] - torch.log(torch.tensor(pos_weight))).sigmoid()
    ways = {f"link@{t}": p > t for t in (.15, .2, .25, .3, .35, .4)}
    for tb in (.35, .5):
        off = out["body"].sigmoid() > tb
        a, b = off.gather(1, u), off.gather(1, v)
        ways[f"body@{tb}"] = (a != b) | (a & b & (p > .3))
    return ways
