"""Write everything the Unity demo needs: the network as ONNX, and objects as piece meshes.

    python scripts/export_unity.py --model outputs/night/b10_attention/model.pt --ids 103,59

The network is exported without its feature code (RiftCore.cs computes the inputs), so only matrix
multiplies, additions, ReLU and Gather remain. Decision D4: no scatter operations.
Outputs go to outputs/unity/ (ignored by Git). Copy that folder into the Unity project's Assets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from audit_v2 import ROOT
from cell_meshes import cell_meshes
from night_model import NightModel

OUT = ROOT / "outputs/unity"
# Fixed on held-out training families, see docs/data-log.md.
DECODE = dict(bodyCutoff=.35, join=.5)


class DemoModel(nn.Module):
    """The same layers as NightModel for one hit, fed with ready-made features."""
    def __init__(self, model):
        super().__init__()
        cfg = model.cfg
        allowed = dict(rule=True, direction="none", geo=True, elastic=False, pool=True)
        for key, value in allowed.items():
            if cfg[key] != value:
                raise ValueError(f"the Unity demo expects {key}={value}")
        self.encode, self.layers, self.head, self.body = model.encode, model.layers, model.head, model.body
        self.attend, self.norms = model.attend, model.norms

    @staticmethod
    def attention(block, x, gap):
        """night_model.Attention written as plain matrix multiplies, for one hit."""
        n, f = x.shape
        size = f // block.heads
        q, k, v = (part.reshape(-1, block.heads, size).transpose(0, 1) for part in block.q(x).split(f, dim=1))
        weight = q @ k.transpose(1, 2) / size ** .5 - block.scale.abs()[:, None, None] * gap[None]
        return block.out((torch.softmax(weight, dim=-1) @ v).transpose(0, 1).reshape(-1, f))

    def forward(self, cells, adjacency, gap, links, u, v):
        x = torch.relu(self.encode(cells))
        share = cells[:, :1] / cells[:, :1].sum(0, keepdim=True)      # share of the object's volume
        for i, layer in enumerate(self.layers):
            whole = (x * share).sum(0, keepdim=True).expand_as(x)     # one summary for every cell
            x = x + torch.relu(layer(torch.cat((x, adjacency @ x, whole), dim=-1)))
            if self.attend is not None:
                x = x + self.attention(self.attend[i], self.norms[i](x), gap)
        a, b = x[u], x[v]
        joined = torch.cat(((a + b) / 2, (a - b).abs(), links), dim=-1)
        return self.body(x).squeeze(-1), self.head(joined).squeeze(-1)


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = NightModel(saved["config"])
    model.load_state_dict(saved["model"])
    return DemoModel(model.eval()), model


def export_model(demo, path):
    n, l = 8, 12
    example = (torch.rand(n, 9), torch.rand(n, n), torch.rand(n, n), torch.rand(l, 11),
               torch.randint(0, n, (l,)), torch.randint(0, n, (l,)))
    cells, links = torch.export.Dim("cells", min=2, max=256), torch.export.Dim("links", min=2, max=4096)
    torch.onnx.export(demo, example, str(path), input_names=["cells", "adjacency", "gap", "links", "u", "v"],
                      output_names=["body", "link"], opset_version=18, dynamo=True, external_data=False,
                      dynamic_shapes=dict(cells={0: cells}, adjacency={0: cells, 1: cells}, gap={0: cells, 1: cells}, links={0: links},
                                          u={0: links}, v={0: links}))
    import onnx
    ops = sorted({node.op_type for node in onnx.load(path).graph.node})
    if any("Scatter" in op for op in ops):
        raise ValueError(f"scatter operation in the exported model: {ops}")
    return ops


def export_object(shape_id, path, pos_weight):
    """One JSON per object. Unity is left-handed, so z is mirrored and triangles are reversed."""
    pieces, s = cell_meshes(shape_id)
    scale, offset = float(s["to_metres_scale"]), s["to_metres_offset"]
    low = min(v[:, 1].min() for v, _ in pieces)
    vertices, triangles, vertex_start, triangle_start = [], [], [0], [0]
    for v, f in pieces:
        w = (v - [0, low, 0]) * [1, 1, -1]
        corners = w[f[:, ::-1]].reshape(-1, 3)          # flat shading: no shared corners
        vertices.append(corners)
        triangles.append(np.arange(len(corners)))
        vertex_start.append(vertex_start[-1] + len(corners))
        triangle_start.append(triangle_start[-1] + len(corners))
    flat = lambda x, digits=5: [round(float(q), digits) for q in np.asarray(x).ravel()]
    data = dict(id=shape_id, cells=len(pieces), scale=scale, posWeight=pos_weight, **DECODE,
                offset=flat([offset[0], offset[1] - low, -offset[2]]),
                xyz=flat(s["cell_centroid"], 7), volume=flat(s["cell_volume"], 10),
                u=s["links"][:, 0].tolist(), v=s["links"][:, 1].tolist(), area=flat(s["link_area"], 9),
                vertexStart=vertex_start, vertices=flat(np.concatenate(vertices)))
    path.write_text(json.dumps(data, separators=(",", ":")))
    return sum(len(v) for v in vertices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ids", default="103,59")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    demo, model = load(args.model)
    print("rift_model.onnx:", ", ".join(export_model(demo, OUT / "rift_model.onnx")))
    for i in map(int, args.ids.split(",")):
        corners = export_object(i, OUT / f"object_{i:05d}.json", model.cfg["pos_weight"])
        print(f"object_{i:05d}.json: 256 pieces, {corners // 3} triangles")


if __name__ == "__main__":
    main()
