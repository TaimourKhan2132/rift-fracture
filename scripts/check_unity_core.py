"""Compile RiftCore.cs outside Unity and compare it with the Python pipeline on real hits.

Needs the .NET SDK (dotnet) and onnxruntime. For every test hit it checks the features, the
network's answer through ONNX, the final pieces, and the radius rule.
    python scripts/check_unity_core.py --model outputs/night/b06_rule_nodir_body/model.pt
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from audit_v2 import DATA, ROOT
from export_unity import DECODE, export_model, load
from fracture_metrics import fragments
from night_train import Data
from validate_rules import radius_groups

# No packages are needed, so the project lists no package sources and builds offline.
PROJECT = """<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>
<TargetFramework>net8.0</TargetFramework><UseAppHost>false</UseAppHost><LangVersion>9</LangVersion></PropertyGroup></Project>"""
PROGRAM = r"""
using System; using System.IO; using System.Linq; using System.Globalization; using Rift;
class Program {
  static float[] F(string s) => s.Split(' ').Select(x => float.Parse(x, CultureInfo.InvariantCulture)).ToArray();
  static int[] I(string s) => s.Split(' ').Select(int.Parse).ToArray();
  static string S(float[] a) => string.Join(" ", a.Select(x => x.ToString("R", CultureInfo.InvariantCulture)));
  static void Main(string[] a) {
    var t = File.ReadAllLines(a[1]);
    var g = new CellGraph { Xyz = F(t[0]), Volume = F(t[1]), U = I(t[2]), V = I(t[3]), Area = F(t[4]) };
    g.N = g.Volume.Length; g.L = g.U.Length; g.Original = Enumerable.Range(0, g.N).ToArray();
    using var o = new StreamWriter(a[2]);
    for (int k = 5; k < t.Length; k++) {
      var h = F(t[k].Split('|')[0]);
      if (a[0] == "features") {
        var x = new Inputs(g, h[0], h[1], h[2], h[3]);
        o.WriteLine(S(x.Cell)); o.WriteLine(S(x.Adjacency)); o.WriteLine(S(x.Link));
        o.WriteLine(string.Join(" ", Fragments.FromRadius(g, h[0], h[1], h[2], h[3])));
      } else {
        var p = t[k].Split('|'); var d = F(p[3]);
        var w = System.Diagnostics.Stopwatch.StartNew();
        o.WriteLine(string.Join(" ", Fragments.FromNetwork(g, F(p[1]), F(p[2]), d[0], d[1], d[2])));
      }
    }
  }
}
"""


def python_fragments(links, body, link, area, volume, body_cutoff, join, pos_weight):
    """The decoder in plain Python: outline of the hole first, then average-linkage grouping."""
    u, v = links.T
    loose = body > np.log(body_cutoff / (1 - body_cutoff))
    hold = np.log(pos_weight) - link
    group = np.arange(len(volume))
    while True:
        a, b = group[u], group[v]
        use = loose[u] & loose[v] & (a != b)
        if not use.any():
            break
        key = np.minimum(a, b)[use] * 1000 + np.maximum(a, b)[use]
        names, inverse = np.unique(key, return_inverse=True)
        mean = np.bincount(inverse, hold[use] * area[use]) / np.bincount(inverse, area[use])
        if mean.max() <= join:
            break
        best = names[mean.argmax()]
        group[group == best % 1000] = best // 1000
    cut = (loose[u] != loose[v]) | (loose[u] & loose[v] & (group[u] != group[v]))
    return fragments(links, cut[None], volume)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ids", default="103,59")
    args = parser.parse_args()
    demo, model = load(args.model)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "app").mkdir()
        (tmp / "app/app.csproj").write_text(PROJECT)
        (tmp / "app/NuGet.config").write_text("<configuration><packageSources><clear /></packageSources></configuration>")
        (tmp / "app/Program.cs").write_text(PROGRAM)
        (tmp / "app/RiftCore.cs").write_text((ROOT / "unity/RiftDemo/RiftCore.cs").read_text())
        subprocess.run(["dotnet", "build", tmp / "app", "-c", "Release", "-o", tmp / "bin"], check=True, capture_output=True)

        def csharp(mode, lines):
            (tmp / "in.txt").write_text("\n".join(lines))
            subprocess.run(["dotnet", tmp / "bin/app.dll", mode, tmp / "in.txt", tmp / "out.txt"], check=True)
            return (tmp / "out.txt").read_text().splitlines()

        export_model(demo, tmp / "m.onnx")
        net = onnxruntime.InferenceSession(tmp / "m.onnx")
        worst, hits_checked, same, rule_same = 0., 0, 0, 0
        for shape_id in map(int, args.ids.split(",")):
            with np.load(DATA / "samples_v2" / f"{shape_id:05d}.npz") as d:
                xyz, volume, links, area, hits, strength = (d[k] for k in (
                    "cell_centroid", "cell_volume", "links", "link_area", "hit_point", "strength"))
            text = lambda a: " ".join(repr(float(x)) if a.dtype.kind == "f" else str(x) for x in a.ravel())
            head = [text(xyz), text(volume), text(links[:, 0]), text(links[:, 1]), text(area)]
            cases = [(h, s) for h in range(0, 50, 3) for s in range(6)]
            got = csharp("features", head + [text(np.append(hits[h], strength[s])) for h, s in cases])
            nums = lambda s, *shape: np.array(s.split(), np.float32).reshape(shape)
            rule = radius_groups(xyz, volume.astype(float), hits, strength)
            answers = []
            data = Data.__new__(Data)                 # the training code's own graph, for one shape
            data.device = "cpu"
            g = dict(xyz=torch.tensor(xyz)[None], volume=torch.tensor(volume)[None], links=torch.tensor(links).long()[None],
                     area=torch.tensor(area)[None], mask=torch.ones(1, len(links), dtype=torch.bool),
                     area_mean=torch.tensor(area).mean()[None])
            adj = np.zeros((len(xyz),) * 2, np.float32)
            adj[links[:, 0], links[:, 1]] = adj[links[:, 1], links[:, 0]] = 1
            g["adj"] = torch.tensor(adj / adj.sum(1, keepdims=True))[None]
            for k, (h, s) in enumerate(cases):
                cell, near, link = nums(got[4*k], -1, 7), nums(got[4*k+1], len(xyz), len(xyz)), nums(got[4*k+2], -1, 11)
                body, broke = net.run(None, dict(cells=cell, adjacency=near, links=link, u=links[:, 0].astype(np.int64),
                                                 v=links[:, 1].astype(np.int64)))
                with torch.no_grad():
                    want = model(g, torch.tensor(hits[h])[None, None], torch.tensor(strength[s])[None, None])
                worst = max(worst, np.abs(want["body"][0, 0].numpy() - body).max(), np.abs(want["link"][0, 0].numpy() - broke).max())
                answers.append((body, broke))
                z = rule[h*6+s]
                expected = fragments(links, (z[links[:, 0]] != z[links[:, 1]])[None], volume.astype(float))[0]
                rule_same += np.array_equal(expected, np.array(got[4*k+3].split(), int))
            tail = f"{DECODE['bodyCutoff']} {DECODE['join']} {model.cfg['pos_weight']}"
            pieces = csharp("group", head + [text(np.append(hits[h], strength[s])) + f"|{text(b)}|{text(l)}|{tail}"
                                             for (h, s), (b, l) in zip(cases, answers)])
            for line, (b, l) in zip(pieces, answers):
                want = python_fragments(links, b, l, area, volume.astype(float), DECODE["bodyCutoff"], DECODE["join"],
                                        model.cfg["pos_weight"])
                same += np.array_equal(want, np.array(line.split(), int))
            hits_checked += len(cases)
    print(f"{hits_checked} hits: largest logit difference {worst:.1e}, same pieces {same}, same radius rule {rule_same}")
    if worst > 1e-2 or same < hits_checked or rule_same < hits_checked:
        raise SystemExit("C# and Python disagree")


if __name__ == "__main__":
    main()
