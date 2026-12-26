"""Send a trained model somewhere you can watch it break things.

    python scripts/ship_model.py outputs/night/p2_128k/model.pt
    python scripts/ship_model.py model.pt --unity C:\\...\\RIFT-K1

Or drag a model.pt file onto Ship_Model.cmd. It writes
    outputs/viewer/models/<name>.rift            drop it into the viewer page (outputs/viewer/index.html)
    <unity>/Assets/RiftDemo/Models/<name>.onnx   and .json, picked up by the demo scene (key M switches)
A .rift file is plain JSON: the ONNX network plus the settings needed to read its answers.
"""
import argparse
import base64
import io
import json
import shutil
import warnings
from pathlib import Path

import torch
from torch import nn

from audit_v2 import ROOT
from big_model import CELL, LINK, load

VIEWER = ROOT / "outputs/viewer"
# night_score.py, chosen on hidden training families: the join limit with the smallest piece-count error.
DECODE = dict(outline="link", cut=.25, join=-.25)


class OneHit(nn.Module):
    """BigModel for a single hit, in plain matrix multiplies that Unity and the browser can run."""
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, cells, links, pairs, adjacency, u, v):
        m = self.m
        x, pair = m.encode(cells), m.pair(pairs)
        for b in m.blocks:
            y = b.norm1(x)
            w = y.shape[-1]
            q, k, val = (t.reshape(-1, b.heads, w // b.heads).permute(1, 0, 2) for t in b.qkv(y).split(w, -1))
            score = q @ k.transpose(1, 2) / (w // b.heads) ** .5 + b.bias(pair).permute(2, 0, 1)
            look = (torch.softmax(score, -1) @ val).permute(1, 0, 2).reshape(-1, w)
            x = x + b.out(look) + b.near(adjacency @ y)
            x = x + b.down(nn.functional.gelu(b.up(b.norm2(x))))
        x = m.last(x)
        a, z = x[u], x[v]
        return m.head(torch.cat(((a + z) / 2, (a - z).abs(), links), -1)).squeeze(-1), m.body(x).squeeze(-1)


def to_onnx(model):
    n, l, p = 7, 11, 3 * model.cfg["physics"]
    example = (torch.rand(n, CELL + p), torch.rand(l, LINK + p), torch.rand(n, n, 3), torch.rand(n, n),
               torch.randint(0, n, (l,)), torch.randint(0, n, (l,)))
    names = ["cells", "links", "pairs", "adjacency", "u", "v"]
    axes = dict(cells={0: "n"}, links={0: "l"}, pairs={0: "n", 1: "n"}, adjacency={0: "n", 1: "n"},
                u={0: "l"}, v={0: "l"}, link={0: "l"}, body={0: "n"})
    out = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The older exporter needs no extra package, so this also runs in the GPU training environment.
        torch.onnx.export(OneHit(model).eval(), example, out, input_names=names, output_names=["link", "body"],
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    return out.getvalue()


def ship(path, name=None, unity=None, decode=DECODE):
    path = Path(path)
    model = load(path)
    name = name or path.parent.name
    how = dict(name=name, format="rift-2", physics=model.cfg["physics"], posWeight=model.cfg["pos_weight"], **decode,
               parameters=sum(p.numel() for p in model.parameters()), hidden=model.cfg["holdout"])
    result = path.parent / "result.json"
    if result.exists():
        final = json.loads(result.read_text())["final"]["slab"]
        how["slabARI"] = round(max(s["ari"] for s in final.values()), 3)
    onnx = to_onnx(model)
    folder = VIEWER / "models"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.rift").write_text(json.dumps(dict(how, onnx=base64.b64encode(onnx).decode())))
    done = [folder / f"{name}.rift"]
    # The page may not list a folder by itself, so keep all shipped models in one script, newest last.
    shipped = sorted(folder.glob("*.rift"), key=lambda f: f.stat().st_mtime)
    (VIEWER / "models.js").write_text("window.RIFT_MODELS = [" + ",\n".join(f.read_text() for f in shipped) + "];\n")
    if unity:
        assets = Path(unity) / "Assets"
        if not assets.is_dir():
            raise SystemExit(f"{unity} is not a Unity project (no Assets folder)")
        target = assets / "RiftDemo/Models"
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{name}.onnx").write_bytes(onnx)
        (target / f"{name}.json").write_text(json.dumps(how))
        done += [target / f"{name}.onnx"]
    return done, how


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--unity", type=Path)
    args = parser.parse_args()
    for f in ("index.html", "rift_core.js"):                 # keep the viewer beside its models up to date
        VIEWER.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "viewer" / f, VIEWER / f)
    done, how = ship(args.model, args.name, args.unity)
    print(f"{how['name']}: {how['parameters']:,} parameters")
    for d in done:
        print("  wrote", d)


if __name__ == "__main__":
    main()
