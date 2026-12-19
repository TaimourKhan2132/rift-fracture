"""Cell-level fracture metrics. Each row is one impact at one strength."""
import numpy as np


def fragments(links, broken, volume):
    """Connected components of holding links, numbered by descending volume.

    Batch disjoint graphs by offsetting cell indices. Each round joins higher
    roots to lower ones, then flattens all paths. Equal volumes use cell order.
    """
    batch, cells = len(broken), len(volume)
    offset = np.arange(batch)[:, None] * cells
    parent = np.arange(batch * cells)
    u, v = links.T
    while True:
        roots = parent.reshape(batch, cells)
        a, b = roots[:, u], roots[:, v]
        join = ~broken & (a != b)
        if not join.any():
            break
        a, b = a[join], b[join]
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]
    sizes = np.bincount(parent, weights=np.tile(volume, batch), minlength=batch*cells)
    order = np.argsort(-sizes.reshape(batch, cells), kind="stable")
    rank = np.argsort(order, axis=1)
    return np.take_along_axis(rank, roots - offset, axis=1)


def pair_counts(labels):
    """Count within-group cell pairs per row without a dense contingency table."""
    rows, cells = labels.shape
    stride = int(labels.max()) + 1
    keys = labels + stride * np.arange(rows)[:, None]
    key, count = np.unique(keys, return_counts=True)
    return np.bincount(key // stride, weights=count * (count - 1) / 2, minlength=rows)


def adjusted_rand(truth, pred):
    cells = truth.shape[1]
    a, b = pair_counts(truth), pair_counts(pred)
    both = pair_counts(truth.astype(np.int64)*cells + pred)
    expected = a*b / (cells*(cells-1)/2)
    scale = (a+b)/2 - expected
    return np.divide(both-expected, scale, out=np.ones_like(scale), where=scale != 0)


def scores(truth, pred, links, volume):
    """Inputs use contiguous IDs with the largest component numbered zero."""
    u, v = links.T
    actual = truth[:, u] != truth[:, v]
    guess = pred[:, u] != pred[:, v]
    actual_off, guess_off = truth != 0, pred != 0
    union = ((actual_off | guess_off)*volume).sum(axis=1)
    overlap = ((actual_off & guess_off)*volume).sum(axis=1)
    return dict(ari=adjusted_rand(truth, pred),
                iou=np.divide(overlap, union, out=np.ones(len(truth)), where=union > 0),
                count_error=np.abs(truth.max(axis=1) - pred.max(axis=1)),
                tp=(actual & guess).sum(axis=1), fp=(~actual & guess).sum(axis=1),
                fn=(actual & ~guess).sum(axis=1), links=np.full(len(truth), len(u)))
