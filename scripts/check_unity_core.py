"""Compile the demo's RiftCore.cs outside Unity and compare it with Python on real hits.

    python scripts/check_unity_core.py outputs/night/p1_28k/model.pt

Checks the network inputs (through the shipped ONNX file), the final pieces and the radius rule.
Needs the .NET SDK (dotnet) and onnxruntime. Physics inputs are measured on 64 sample points per
cell instead of voxels, so for models that use them the comparison is close, not exact.
"""
import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime

from audit_v2 import DATA, ROOT
from big_model import load
from export_unity import sample_points
from fracture_metrics import fragments
from impact_physics import shape_physics
from night_score import group_loose, outline
from ship_model import DECODE, to_onnx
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
    bool usePhysics = t[7] == "1";
    var samples = F(t[5]); var sigma = F(t[6]);
    using var o = new StreamWriter(a[2]);
    if (a[0] == "features") o.WriteLine(S(Inputs.Pairs(g)));
    double ms = 0; int timed = 0; var w = System.Diagnostics.Stopwatch.StartNew();
    var impact = new ImpactPhysics(g, samples, g.N);
    Console.Write(w.Elapsed.TotalMilliseconds.ToString(CultureInfo.InvariantCulture) + " ");
    for (int k = 8; k < t.Length; k++) {
      var p = t[k].Split('|'); var h = F(p[0]);
      if (a[0] == "features") {
        w.Restart();
        var x = new Inputs(g, h[0], h[1], h[2], h[3], usePhysics ? impact.Hit(h[0], h[1], h[2], sigma[(int)h[4]]) : null);
        if (k > 24) { ms += w.Elapsed.TotalMilliseconds; timed++; }   // skip warm-up
        o.WriteLine(S(x.Cell)); o.WriteLine(S(x.Adjacency)); o.WriteLine(S(x.Link));
        o.WriteLine(string.Join(" ", Fragments.FromRadius(g, h[0], h[1], h[2], h[3])));
      } else {
        var l = F(p[1]); var d = F(p[2]);
        w.Restart(); var r = Fragments.FromNetwork(g, l, d[0], d[1], d[2]);
        if (k > 24) { ms += w.Elapsed.TotalMilliseconds; timed++; }
        o.WriteLine(string.Join(" ", r));
      }
    }
    Console.WriteLine((ms / timed).ToString(CultureInfo.InvariantCulture));
  }
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--ids", default="12,103,59")
    args = parser.parse_args()
    import torch
    model = load(args.model)
    physics, times, worst, count, same, rule_same = model.cfg["physics"], {}, 0., 0, 0, 0
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    shape_net, net = (onnxruntime.InferenceSession(x, options) for x in to_onnx(model))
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
                                  capture_output=True, text=True).stdout.split()
            times.setdefault("physics set-up per object", []).append(float(done[0]))
            times.setdefault(mode, []).append(float(done[1]))
            return (tmp / "out.txt").read_text().splitlines()

        for i in map(int, args.ids.split(",")):
            path = DATA / "samples_v2" / f"{i:05d}.npz"
            with np.load(path) as d:
                s = {k: d[k] for k in d.files}
            r, sigma, loose = shape_physics(path, "cpu")
            xyz, volume, links, area = s["cell_centroid"], s["cell_volume"], s["links"].astype(int), s["link_area"]
            u, v = links.T
            text = lambda a: " ".join(repr(float(x)) if np.asarray(a).dtype.kind == "f" else str(x) for x in np.ravel(a))
            head = [text(xyz), text(volume), text(u), text(v), text(area), text(sample_points(s)), text(sigma.numpy()), str(int(physics))]
            cases = [(h, k) for h in range(0, 50, 3) for k in range(6)]
            got = csharp("features", head + [text(np.array([*s["hit_point"][h], s["strength"][k], k], float)) for h, k in cases])
            nums = lambda line, *shape: np.array(line.split(), np.float32).reshape(shape)
            zone = radius_groups(xyz, volume.astype(float), s["hit_point"], s["strength"])
            t = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
            adj = np.zeros((256, 256), np.float32)
            adj[u, v] = adj[v, u] = 1
            touching = np.bincount(links.ravel(), np.repeat(area, 2), 256)
            answers = []
            start = time.perf_counter()
            heed = shape_net.run(None, dict(pairs=nums(got[0], 256, 256, 3)))[0]
            times.setdefault("network, once per object", []).append(1000 * (time.perf_counter() - start))
            got = got[1:]
            for j, (h, k) in enumerate(cases):
                feed = dict(cells=nums(got[4*j], 256, -1), adjacency=nums(got[4*j+1], 256, 256), heed=heed,
                            links=nums(got[4*j+2], len(links), -1), u=u, v=v)
                start = time.perf_counter()
                link = net.run(["link"], feed)[0]
                times.setdefault("network, per hit", []).append(1000 * (time.perf_counter() - start))
                row = 6 * h + k
                g = dict(xyz=t(xyz), volume=t(volume), links=torch.as_tensor(links)[None], area=t(area), area_mean=t(area.mean()),
                         adj=t(adj / adj.sum(1, keepdims=True)), geo=t(np.stack((touching / volume ** (2 / 3) / 5, adj.sum(1) / 12), -1)),
                         r=r[None, h][None], sigma=sigma[None, k][None], loose=loose[None, row][None])
                with torch.no_grad():
                    want = model(g, t(s["hit_point"][h])[None], t(s["strength"][k])[None])["link"][0, 0].numpy()
                worst = max(worst, float(np.abs(want - link).max()))
                answers.append(link)
                expected = fragments(links, (zone[row][u] != zone[row][v])[None], volume.astype(float))[0]
                rule_same += np.array_equal(expected, np.array(got[4*j+3].split(), int))
            weight = model.cfg["pos_weight"]
            tail = f"{DECODE['cut']} {DECODE['join']} {weight}"
            lines = csharp("group", head + [f"0 0 0|{text(a)}|{tail}" for a in answers])
            for line, a in zip(lines, answers):
                odds = (a - np.log(weight))[None]
                hole = outline("link", DECODE["cut"], links, odds, None, volume.astype(float))[0]
                want = fragments(links, group_loose(links, hole, -odds[0], area, [DECODE["join"]])[0][None], volume.astype(float))[0]
                same += np.array_equal(want, np.array(line.split(), int))
            count += len(cases)
    print(f"{count} hits: largest logit difference {worst:.1e}, same pieces {same}, same radius rule {rule_same}")
    print("Average ms on this CPU, one thread: " + ", ".join(f"{k} {np.mean(x):.2f}" for k, x in times.items()) + " (not Unity timings)")
    if same < count or rule_same < count or (not physics and worst > 1e-2):
        raise SystemExit("C# and Python disagree")


if __name__ == "__main__":
    main()
