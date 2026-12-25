"""The physics part of the teacher, on 256 cells: how a hit spreads through the object.

fracture-modes spreads the hit with one step of a diffusion equation (Sellan et al. 2022, Sec. 3.4)
and breaks neighbouring pieces whose movements differ by more than a threshold. On our cells:

    (M + h K) r = M d       d = 1 within 0.05 of the hit, M = cell volumes,
                            K = springs between touching cells (face area / distance), h = 1/30
    jump of a link = |r_u - r_v|,   break it when jump > sigma(strength)

sigma is set per shape exactly like decision D3: the average hit breaks off the requested share.
It uses 100 random surface points of our own, never the dataset's labels or thresholds.
Per shape: one 256 x 256 solve plus the calibration. Per hit: one small matrix product.
"""
import numpy as np
import torch

from night_model import components

STEP, BALL, CALIBRATION = 1 / 30, .05, 100


def spread_matrix(xyz, volume, links, area):
    """(M + hK)^-1 for one shape, double precision."""
    u, v = links.T
    w = (area / (xyz[u] - xyz[v]).norm(dim=-1)).double()
    k = torch.diag(volume.double())
    k[u, v] -= STEP * w
    k[v, u] -= STEP * w
    k.diagonal().index_add_(0, u, STEP * w)
    k.diagonal().index_add_(0, v, STEP * w)
    return torch.linalg.inv(k)


def load_vector(points, cell, voxel_volume, hits, cells=256):
    """Volume of every cell that lies within BALL of each hit: (hits, cells)."""
    out = torch.zeros(len(hits), cells, dtype=torch.float64, device=points.device)
    for k, hit in enumerate(hits):
        near = cell[(points - hit).square().sum(1) < BALL ** 2]
        out[k] = torch.bincount(near, minlength=cells).double() * voxel_volume
    return out


def loose_share(links, broken, volume):
    """Cells outside the largest group, and their share of the volume, per row of `broken`."""
    n, k = len(volume), len(broken)
    mask = torch.ones_like(broken)
    label = components(links.expand(k, -1, 2), mask, broken, n)
    size = torch.zeros(k, n, dtype=torch.float64, device=volume.device).scatter_add_(
        1, label, volume.double().expand(k, n))
    off = label != size.argmax(1, keepdim=True)
    return off, (off * volume).sum(1) / volume.sum()


def surface_points(grid, origin, spacing, count, seed):
    """Random points on the outside faces of the voxels, evenly by area."""
    inside = np.pad(grid >= 0, 1)
    faces = []
    for axis in range(3):
        for step in (-1, 1):
            open_side = inside & ~np.roll(inside, -step, axis)
            index = np.argwhere(open_side) - 1
            centre = index + .5
            centre[:, axis] += .5 * step
            faces.append(centre)
    faces = np.concatenate(faces)
    rng = np.random.default_rng(seed)
    return origin + (faces[rng.integers(len(faces), size=count)] + 0.) * spacing


def shape_physics(path, device):
    """Everything the network may use for one shape: r (50, N), sigma (6), loose cells (300, N)."""
    with np.load(path, allow_pickle=False) as d:
        s = {k: d[k] for k in ("cell_centroid", "cell_volume", "links", "link_area", "hit_point", "strength",
                               "cell_grid", "voxel_origin", "voxel_spacing")}
    put = lambda x, t=torch.float32: torch.as_tensor(np.asarray(x), dtype=t, device=device)
    spacing = float(s["voxel_spacing"])
    index = np.argwhere(s["cell_grid"] >= 0)
    points = put(s["voxel_origin"] + (index + .5) * spacing)
    cell = put(s["cell_grid"][tuple(index.T)], torch.long)
    links, volume = put(s["links"], torch.long), put(s["cell_volume"])
    inverse = spread_matrix(put(s["cell_centroid"]), volume, links, put(s["link_area"]))
    seed = int(path.stem)
    own = put(surface_points(s["cell_grid"], s["voxel_origin"], spacing, CALIBRATION, seed))
    voxel_volume = spacing ** 3
    u, v = links.T
    spread = lambda hits: load_vector(points, cell, voxel_volume, hits, len(volume)) @ inverse
    r_own, r = spread(own), spread(put(s["hit_point"]))
    jump = (r_own[:, u] - r_own[:, v]).abs()
    goal = put(s["strength"], torch.float64)
    low = jump[jump > 0].min().log().expand(len(goal)).clone()
    high = (jump.max() * 2).log().expand(len(goal)).clone()
    for _ in range(18):                                    # bisection, all strengths at once
        middle = (low + high) / 2
        broken = jump[None] > middle.exp()[:, None, None]
        share = loose_share(links, broken.flatten(0, 1), volume)[1].reshape(len(goal), -1).mean(1)
        low, high = torch.where(share > goal, middle, low), torch.where(share > goal, high, middle)
    sigma = high.exp()
    jump = (r[:, u] - r[:, v]).abs()
    broken = (jump[:, None] > sigma[None, :, None]).flatten(0, 1)
    loose = loose_share(links, broken, volume)[0]
    return r.float(), sigma.float(), loose


def all_physics(ids, folder, device, cache):
    """Same for many shapes, kept in one file so later runs start at once."""
    if cache.exists():
        with np.load(cache) as d:
            if np.array_equal(d["ids"], ids):
                return (torch.as_tensor(d["r"], device=device), torch.as_tensor(d["sigma"], device=device),
                        torch.as_tensor(np.unpackbits(d["loose"], axis=-1).astype(bool), device=device))
    parts = []
    for k, i in enumerate(ids):
        parts.append(shape_physics(folder / f"{i:05d}.npz", device))
        if k % 100 == 0:
            print(f"   impact physics: {k}/{len(ids)} shapes", flush=True)
    r, sigma, loose = (torch.stack(p) for p in zip(*parts))
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, r=r.cpu().numpy(), sigma=sigma.cpu().numpy(), loose=np.packbits(loose.cpu().numpy(), axis=-1))
    tmp.replace(cache)
    return r, sigma, loose
