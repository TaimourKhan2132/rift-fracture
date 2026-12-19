"""One static v2 graph, many impacts. Only geometry and impact inputs enter forward()."""
import numpy as np
import torch
from torch import nn

from audit_v2 import DATA


def training_args(parser):
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check the active Python interpreter and PyTorch build.")
    torch.set_num_threads(3)
    print(f"Device: {torch.cuda.get_device_name(0) if args.device == 'cuda' else 'CPU'} "
          f"(torch {torch.__version__})")
    return args


class Shape:
    def __init__(self, shape_id, device="cpu"):
        with np.load(DATA / "samples_v2" / f"{shape_id:05d}.npz", allow_pickle=False) as d:
            self.xyz = torch.from_numpy(d["cell_centroid"])
            self.volume = torch.from_numpy(d["cell_volume"])
            self.links = torch.from_numpy(d["links"]).long()
            self.area = torch.from_numpy(d["link_area"])
            self.hits = torch.from_numpy(d["hit_point"])
            self.strength = torch.from_numpy(d["strength"])
            self.target = torch.from_numpy(d["link_broken"]).flatten(0, 1)
            self.truth = d["cell_fragment"].reshape(300, -1)
        u, v = self.links.T
        adjacency = torch.zeros(len(self.xyz), len(self.xyz))
        adjacency[u, v] = adjacency[v, u] = 1
        self.adj = adjacency / adjacency.sum(1, keepdim=True).clamp_min(1)

        # Transfer geometry once per shape. Keep CPU copies for NumPy scoring.
        self.geometry = tuple(x.to(device) for x in
                              (self.xyz, self.volume, self.links, self.area, self.adj))
        self.hits = self.hits.to(device)
        self.strength = self.strength.to(device)

    def inputs(self, rows, blind=False):
        # Row 6*h+s is hit h at strength index s. Zero both inputs for B3.
        h, s = self.hits[rows // 6], self.strength[rows % 6]
        if blind:
            h, s = torch.zeros_like(h), torch.zeros_like(s)
        return (*self.geometry, h, s)


class LinkModel(nn.Module):
    """Depth zero gives an independent per-link MLP. B3 and GNN use four rounds."""
    def __init__(self, depth=4, width=24):
        super().__init__()
        self.encode = nn.Linear(9, width)
        self.layers = nn.ModuleList(nn.Linear(2*width, width) for _ in range(depth))
        self.head = nn.Sequential(nn.Linear(2*width + 5, 48), nn.ReLU(),
                                  nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, xyz, volume, links, area, adj, hits, strength):
        # Mesh coordinates are in units of the object's longest side.
        batch = len(hits)
        def repeat(features):
            return features.unsqueeze(0).expand(batch, -1, -1)

        rel = xyz - hits[:, None, :]
        distance = rel.norm(dim=-1, keepdim=True)
        size = volume / volume.mean()
        power = strength[:, None, None] / .12
        geometry = repeat(torch.cat((xyz, size[:, None]), dim=1))
        x = torch.cat((geometry, rel, distance, power.expand_as(distance)), dim=-1)
        x = self.encode(x).relu()
        for layer in self.layers:
            x = x + layer(torch.cat((x, adj @ x), dim=-1)).relu()

        # A link is undirected. Reversing its endpoints cannot change the logit.
        u, v = links.T
        a, b = x.index_select(1, u), x.index_select(1, v)
        midpoint = (xyz[u] + xyz[v]) * .5
        radius = (midpoint - hits[:, None, :]).norm(dim=-1, keepdim=True)
        length = (xyz[u] - xyz[v]).norm(dim=-1)
        geom = repeat(torch.stack((area / area.mean(), length * 10), dim=1))
        # Measure distance also in typical cell widths to distinguish thin shapes.
        scaled = radius / volume.mean().pow(1/3)
        features = torch.cat(((a+b)*.5, (a-b).abs(), geom, radius, scaled,
                              power.expand_as(radius)), dim=-1)
        return self.head(features).squeeze(-1)
