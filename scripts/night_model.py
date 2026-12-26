"""Helpers for training and scoring on the GPU, in batches of shapes and impacts.

Tensors carry two leading axes: B shapes, and C impacts on each of those shapes.
N = 256 cells, L = the longest link list in the batch (shorter ones are padded and masked).
"""
import torch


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
