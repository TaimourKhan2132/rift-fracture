"""Send a trained model somewhere you can watch it break things.

    python scripts/ship_model.py outputs/night/p2_128k/model.pt
    python scripts/ship_model.py model.pt --unity C:\\...\\RIFT-K1

Or drag a model.pt file onto Ship_Model.cmd. It writes
    outputs/viewer/models/<name>.rift            drop it into the viewer page (outputs/viewer/index.html)
    <unity>/Assets/RiftDemo/Models/<name>.onnx   with _shape.onnx and .json, picked up by the demo scene (key M switches)
If the Unity project has no demo yet, the scripts and the objects (made by export_unity.py) are copied in first.
A .rift file is plain JSON: the ONNX network plus the settings needed to read its answers.
"""
import argparse
import base64
import io
import json
import shutil
import warnings
from pathlib import Path
from unittest import mock

import torch
from torch import nn
from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

from audit_v2 import ROOT
from big_model import CELL, LINK, load

VIEWER = ROOT / "outputs/viewer"
# night_score.py, chosen on hidden training families: the join limit with the smallest piece-count error.
DECODE = dict(outline="link", cut=.25, join=-.25)


class ShapePart(nn.Module):
    """The part of BigModel that only depends on the object: how much every cell heeds every other.
    Runs once per object (and again after damage), not once per hit."""
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, pairs):
        pair = self.m.pair(pairs)
        return torch.cat([b.bias(pair) for b in self.m.blocks], -1).permute(2, 0, 1)      # blocks x heads, N, N


class HitPart(nn.Module):
    """The rest, for a single hit, in plain matrix multiplies that Unity and the browser can run."""
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, cells, links, heed, adjacency, u, v):
        m = self.m
        x = m.encode(cells)
        for i, b in enumerate(m.blocks):
            y = b.norm1(x)
            w = y.shape[-1]
            q, k, val = (t.reshape(-1, b.heads, w // b.heads).permute(1, 0, 2) for t in b.qkv(y).split(w, -1))
            score = q @ k.transpose(1, 2) / (w // b.heads) ** .5 + heed[i * b.heads:(i + 1) * b.heads]
            look = (torch.softmax(score, -1) @ val).permute(1, 0, 2).reshape(-1, w)
            x = x + b.out(look) + b.near(adjacency @ y)
            x = x + b.down(nn.functional.gelu(b.up(b.norm2(x))))
        x = m.last(x)
        a, z = x[u], x[v]
        return m.head(torch.cat(((a + z) / 2, (a - z).abs(), links), -1)).squeeze(-1), m.body(x).squeeze(-1)


def to_onnx(model):
    """Two ONNX files as bytes: (shape part, hit part)."""
    n, l, p = 7, 11, 3 * model.cfg["physics"]
    heed = sum(b.heads for b in model.blocks)

    def export(part, example, inputs, outputs, axes):
        out = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # The older exporter builds the file without extra packages. Only its last step asks for `onnx`, to add
            # onnx-script functions. RIFT has none, so skip that step: the GPU training environment has no `onnx`.
            with mock.patch.object(onnx_proto_utils, "_add_onnxscript_fn", lambda model, _: model):
                torch.onnx.export(part.eval(), example, out, input_names=inputs, output_names=outputs,
                                  dynamic_axes=axes, opset_version=17, dynamo=False)
        return out.getvalue()
    square = {0: "n", 1: "n"}
    shape = export(ShapePart(model), (torch.rand(n, n, 3),), ["pairs"], ["heed"], dict(pairs=square, heed={1: "n", 2: "n"}))
    hit = export(HitPart(model), (torch.rand(n, CELL + p), torch.rand(l, LINK + p), torch.rand(heed, n, n), torch.rand(n, n),
                                  torch.randint(0, n, (l,)), torch.randint(0, n, (l,))),
                 ["cells", "links", "heed", "adjacency", "u", "v"], ["link", "body"],
                 dict(cells={0: "n"}, links={0: "l"}, heed={1: "n", 2: "n"}, adjacency=square, u={0: "l"}, v={0: "l"},
                      link={0: "l"}, body={0: "n"}))
    return shape, hit


def ship(path, name=None, unity=None, decode=DECODE):
    path = Path(path)
    model = load(path)
    name = name or path.parent.name
    how = dict(name=name, format="rift-3", physics=model.cfg["physics"], posWeight=model.cfg["pos_weight"], **decode,
               parameters=sum(p.numel() for p in model.parameters()), hidden=model.cfg["holdout"])
    result = path.parent / "result.json"
    if result.exists():
        final = json.loads(result.read_text())["final"]["slab"]
        how["slabARI"] = round(max(s["ari"] for s in final.values()), 3)
    shape, hit = to_onnx(model)
    text = lambda data: base64.b64encode(data).decode()
    folder = VIEWER / "models"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.rift").write_text(json.dumps(dict(how, shape=text(shape), hit=text(hit))))
    done = [folder / f"{name}.rift"]
    # The page may not list a folder by itself, so keep all shipped models in one script, newest last.
    shipped = sorted(folder.glob("*.rift"), key=lambda f: f.stat().st_mtime)
    (VIEWER / "models.js").write_text("window.RIFT_MODELS = [" + ",\n".join(f.read_text() for f in shipped) + "];\n")
    if unity:
        assets = Path(unity) / "Assets"
        if not assets.is_dir():
            raise SystemExit(f"{unity} is not a Unity project (no Assets folder)")
        packed = ROOT / "outputs/unity/RiftDemo/Generated"
        if not (assets / "RiftDemo/RiftCore.cs").exists():
            if not packed.is_dir():
                raise SystemExit("No objects for Unity yet. Run scripts/export_unity.py first.")
            shutil.copytree(ROOT / "unity/RiftDemo", assets / "RiftDemo", dirs_exist_ok=True)
            shutil.copytree(packed, assets / "RiftDemo/Generated", dirs_exist_ok=True)
            done.append(assets / "RiftDemo")
        target = assets / "RiftDemo/Models"
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{name}_shape.onnx").write_bytes(shape)
        (target / f"{name}.onnx").write_bytes(hit)
        (target / f"{name}.json").write_text(json.dumps(how))
        done += [target / f"{name}.onnx"]
    return done, how


def put_viewer_beside_models():
    VIEWER.mkdir(parents=True, exist_ok=True)
    for f in ("index.html", "rift_core.js"):
        shutil.copy(ROOT / "viewer" / f, VIEWER / f)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--unity", type=Path)
    args = parser.parse_args()
    put_viewer_beside_models()
    done, how = ship(args.model, args.name, args.unity)
    print(f"{how['name']}: {how['parameters']:,} parameters")
    for d in done:
        print("  wrote", d)


if __name__ == "__main__":
    main()
