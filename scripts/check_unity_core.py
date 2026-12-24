"""Compile RiftCore.cs outside Unity and compare it with the Python pipeline on real hits.

Needs the .NET SDK (dotnet) and onnxruntime. For every test hit it checks the features, the
network's answer through ONNX, the final pieces, and the radius rule.
    python scripts/check_unity_core.py --model outputs/night/b10_attention/model.pt
"""
import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from audit_v2 import DATA, ROOT
from export_unity import DECODE, export_model, load
from fracture_metrics import fragments
from night_score import group_loose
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
    double ms = 0; int timed = 0; var w = new System.Diagnostics.Stopwatch();
    for (int k = 5; k < t.Length; k++) {
      var h = F(t[k].Split('|')[0]);
      if (a[0] == "features") {
        w.Restart(); var x = new Inputs(g, h[0], h[1], h[2], h[3]);
        if (k > 24) { ms += w.Elapsed.TotalMilliseconds; timed++; }   // skip warm-up
        o.WriteLine(S(x.Cell)); o.WriteLine(S(x.Adjacency)); o.WriteLine(S(x.Gap)); o.WriteLine(S(x.Link));
        o.WriteLine(string.Join(" ", Fragments.FromRadius(g, h[0], h[1], h[2], h[3])));
      } else {
        var p = t[k].Split('|'); var d = F(p[3]);
        var b = F(p[1]); var l = F(p[2]);
        w.Restart(); var r = Fragments.FromNetwork(g, b, l, d[0], d[1], d[2]);
        if (k > 24) { ms += w.Elapsed.TotalMilliseconds; timed++; }
        o.WriteLine(string.Join(" ", r));
      }
    }
    Console.WriteLine((ms / timed).ToString(CultureInfo.InvariantCulture));
  }
}
"""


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
            done = subprocess.run(["dotnet", tmp / "bin/app.dll", mode, tmp / "in.txt", tmp / "out.txt"], check=True,
                                  capture_output=True, text=True)
            times.setdefault(mode, []).append(float(done.stdout))
            return (tmp / "out.txt").read_text().splitlines()

        export_model(demo, tmp / "m.onnx")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        net = onnxruntime.InferenceSession(tmp / "m.onnx", options)
        times = {}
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
            g = dict(xyz=torch.tensor(xyz)[None], volume=torch.tensor(volume)[None], links=torch.tensor(links).long()[None],
                     area=torch.tensor(area)[None], mask=torch.ones(1, len(links), dtype=torch.bool),
                     area_mean=torch.tensor(area).mean()[None])
            adj = np.zeros((len(xyz),) * 2, np.float32)
            adj[links[:, 0], links[:, 1]] = adj[links[:, 1], links[:, 0]] = 1
            touching = np.bincount(links.ravel(), np.repeat(area, 2), len(xyz))
            g["geo"] = torch.tensor(np.stack((touching / volume ** (2 / 3) / 5, adj.sum(1) / 12), -1).astype(np.float32))[None]
            g["gap"] = torch.cdist(g["xyz"], g["xyz"]) / g["volume"].mean() ** (1 / 3)
            g["adj"] = torch.tensor(adj / adj.sum(1, keepdims=True))[None]
            for k, (h, s) in enumerate(cases):
                cell, link = nums(got[5*k], -1, 9), nums(got[5*k+3], -1, 11)
                near, gap = (nums(got[5*k+j], len(xyz), len(xyz)) for j in (1, 2))
                start = time.perf_counter()
                body, broke = net.run(None, dict(cells=cell, adjacency=near, gap=gap, links=link, u=links[:, 0].astype(np.int64),
                                                 v=links[:, 1].astype(np.int64)))
                times.setdefault("network", []).append(1000 * (time.perf_counter() - start))
                with torch.no_grad():
                    want = model(g, torch.tensor(hits[h])[None, None], torch.tensor(strength[s])[None, None])
                worst = max(worst, np.abs(want["body"][0, 0].numpy() - body).max(), np.abs(want["link"][0, 0].numpy() - broke).max())
                answers.append((body, broke))
                z = rule[h*6+s]
                expected = fragments(links, (z[links[:, 0]] != z[links[:, 1]])[None], volume.astype(float))[0]
                rule_same += np.array_equal(expected, np.array(got[5*k+4].split(), int))
            tail = f"{DECODE['bodyCutoff']} {DECODE['join']} {model.cfg['pos_weight']}"
            pieces = csharp("group", head + [text(np.append(hits[h], strength[s])) + f"|{text(b)}|{text(l)}|{tail}"
                                             for (h, s), (b, l) in zip(cases, answers)])
            for line, (b, l) in zip(pieces, answers):
                loose = b > np.log(DECODE["bodyCutoff"] / (1 - DECODE["bodyCutoff"]))
                cut = group_loose(links.astype(int), loose, np.log(model.cfg["pos_weight"]) - l, area, [DECODE["join"]])[0]
                want = fragments(links, cut[None], volume.astype(float))[0]
                same += np.array_equal(want, np.array(line.split(), int))
            hits_checked += len(cases)
    print(f"{hits_checked} hits: largest logit difference {worst:.1e}, same pieces {same}, same radius rule {rule_same}")
    print("Average ms per hit on this CPU, one thread: " +
          ", ".join(f"{k} {np.mean(v):.2f}" for k, v in times.items()) + " (not Unity timings)")
    if worst > 1e-2 or same < hits_checked or rule_same < hits_checked:
        raise SystemExit("C# and Python disagree")


if __name__ == "__main__":
    main()
