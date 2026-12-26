// RIFT demo, the part with no Unity in it: turn a hit into network inputs, and network
// outputs into pieces. Kept separate so it can be checked against Python outside Unity
// (scripts/check_unity_core.py). All positions are in the object's unit box.

using System;
using System.Collections.Generic;

namespace Rift
{
    /// The cells of one object that are still standing, and the links between them.
    public class CellGraph
    {
        public int N, L;
        public float[] Xyz;      // 3 per cell
        public float[] Volume;   // 1 per cell
        public int[] U, V;       // the two cells of every link
        public float[] Area;     // shared face of every link
        public int[] Original;   // index of each cell in the intact object

        /// Keep only some cells. Used after a hit, so the next hit sees the damaged object.
        public CellGraph Keep(Func<int, bool> alive)
        {
            var map = new int[N];
            var ids = new List<int>();
            for (int i = 0; i < N; i++) { map[i] = alive(i) ? ids.Count : -1; if (map[i] >= 0) ids.Add(i); }
            var links = new List<int>();
            for (int e = 0; e < L; e++) if (map[U[e]] >= 0 && map[V[e]] >= 0) links.Add(e);
            var g = new CellGraph
            {
                N = ids.Count, L = links.Count, Xyz = new float[3 * ids.Count], Volume = new float[ids.Count],
                U = new int[links.Count], V = new int[links.Count], Area = new float[links.Count],
                Original = new int[ids.Count]
            };
            for (int i = 0; i < g.N; i++)
            {
                Array.Copy(Xyz, 3 * ids[i], g.Xyz, 3 * i, 3);
                g.Volume[i] = Volume[ids[i]];
                g.Original[i] = Original[ids[i]];
            }
            for (int e = 0; e < g.L; e++)
            {
                g.U[e] = map[U[links[e]]]; g.V[e] = map[V[links[e]]]; g.Area[e] = Area[links[e]];
            }
            return g;
        }
    }

    /// Everything the network reads for one hit. Same numbers as BigModel.inputs in big_model.py.
    public class Inputs
    {
        public readonly int CellFeatures = 9, LinkFeatures = 11;
        public float[] Cell, Adjacency, Link;

        /// physics may be null: then the network only gets the shape and the hit.
        public Inputs(CellGraph g, float hx, float hy, float hz, float strength, ImpactPhysics.Answer physics = null)
        {
            if (physics != null) { CellFeatures = 12; LinkFeatures = 14; }
            int n = g.N;
            float meanVolume = 0, meanArea = 0;
            foreach (float v in g.Volume) meanVolume += v;
            float total = meanVolume;
            meanVolume /= n;
            foreach (float a in g.Area) meanArea += a;
            meanArea /= Math.Max(1, g.L);
            float width = (float)Math.Pow(meanVolume, 1.0 / 3.0), power = strength / .12f;

            var distance = new float[n];
            var order = new int[n];
            for (int i = 0; i < n; i++)
            {
                distance[i] = Length(g.Xyz[3 * i] - hx, g.Xyz[3 * i + 1] - hy, g.Xyz[3 * i + 2] - hz);
                order[i] = i;
            }
            // Where would the radius rule put each cell? (rule_position in night_model.py)
            Array.Sort((float[])distance.Clone(), order);
            var rank = new float[3 * n];
            float nearer = 0;
            foreach (int i in order)
            {
                float share = g.Volume[i] / total, q = nearer + share / 2;
                nearer += share;
                float ratio = Math.Clamp((float)Math.Log(Math.Max(q / strength, 1e-4f)), -3f, 3f);
                rank[3 * i] = q;
                rank[3 * i + 1] = ratio / 3;
                rank[3 * i + 2] = 1f / (1f + (float)Math.Exp(4 * ratio));
            }

            // How much of each cell's surface touches a neighbour, and how many neighbours it has.
            // After a hit the cells beside the hole lose neighbours, so the network can see the damage.
            var touching = new float[n];
            var degree = new int[n];
            for (int e = 0; e < g.L; e++)
            {
                touching[g.U[e]] += g.Area[e]; touching[g.V[e]] += g.Area[e];
                degree[g.U[e]]++; degree[g.V[e]]++;
            }

            Cell = new float[n * CellFeatures];
            for (int i = 0; i < n; i++)
            {
                int k = i * CellFeatures;
                Cell[k] = g.Volume[i] / meanVolume;
                Cell[k + 1] = distance[i];
                Cell[k + 2] = distance[i] / width / 10;
                Cell[k + 3] = power;
                Array.Copy(rank, 3 * i, Cell, k + 4, 3);
                Cell[k + 7] = touching[i] / (float)Math.Pow(g.Volume[i], 2.0 / 3.0) / 5;
                Cell[k + 8] = degree[i] / 12f;
                if (physics == null) continue;
                Cell[k + 9] = physics.Level(physics.Reach[i]);
                Cell[k + 10] = (float)(physics.Reach[i] / physics.Top);
                Cell[k + 11] = physics.Label[i] != 0 ? 1 : 0;
            }

            // Row i averages over the neighbours of cell i.
            Adjacency = new float[n * n];
            for (int e = 0; e < g.L; e++)
            {
                int u = g.U[e], v = g.V[e];
                Adjacency[u * n + v] = 1f / degree[u];
                Adjacency[v * n + u] = 1f / degree[v];
            }

            Link = new float[g.L * LinkFeatures];
            for (int e = 0; e < g.L; e++)
            {
                int u = 3 * g.U[e], v = 3 * g.V[e], k = e * LinkFeatures;
                float dx = g.Xyz[u] - g.Xyz[v], dy = g.Xyz[u + 1] - g.Xyz[v + 1], dz = g.Xyz[u + 2] - g.Xyz[v + 2];
                float radius = Length((g.Xyz[u] + g.Xyz[v]) / 2 - hx, (g.Xyz[u + 1] + g.Xyz[v + 1]) / 2 - hy,
                                      (g.Xyz[u + 2] + g.Xyz[v + 2]) / 2 - hz);
                Link[k] = g.Area[e] / meanArea;
                Link[k + 1] = Length(dx, dy, dz) * 10;
                Link[k + 2] = radius;
                Link[k + 3] = radius / width;
                Link[k + 4] = power;
                for (int j = 0; j < 3; j++)
                {
                    Link[k + 5 + j] = (rank[u + j] + rank[v + j]) / 2;
                    Link[k + 8 + j] = Math.Abs(rank[u + j] - rank[v + j]);
                }
                if (physics == null) continue;
                double ru = physics.Reach[g.U[e]], rv = physics.Reach[g.V[e]];
                Link[k + 11] = physics.Level(Math.Abs(ru - rv));
                Link[k + 12] = (float)(Math.Abs(ru - rv) / Math.Max(ru + rv, 1e-12));
                Link[k + 13] = (physics.Label[g.U[e]] != 0) != (physics.Label[g.V[e]] != 0) ? 1 : 0;
            }
        }

        /// For every two cells: distance in cell widths (two forms), and whether they touch.
        /// Depends on the object only, so its part of the network runs once per object, not per hit.
        public static float[] Pairs(CellGraph g)
        {
            int n = g.N;
            float total = 0;
            foreach (float v in g.Volume) total += v;
            float width = (float)Math.Pow(total / n, 1.0 / 3.0);
            var pairs = new float[3 * n * n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    float gap = Length(g.Xyz[3 * i] - g.Xyz[3 * j], g.Xyz[3 * i + 1] - g.Xyz[3 * j + 1],
                        g.Xyz[3 * i + 2] - g.Xyz[3 * j + 2]) / width;
                    pairs[3 * (i * n + j)] = gap / 5;
                    pairs[3 * (i * n + j) + 1] = (float)Math.Exp(-gap);
                }
            for (int e = 0; e < g.L; e++)
                pairs[3 * (g.U[e] * n + g.V[e]) + 2] = pairs[3 * (g.V[e] * n + g.U[e]) + 2] = 1;
            return pairs;
        }

        static float Length(float x, float y, float z) => (float)Math.Sqrt(x * x + y * y + z * z);
    }

    /// The physics part of the teacher on our cells (impact_physics.py): one diffusion step spreads
    /// the hit, and a link breaks when its two cells move apart by more than a threshold.
    public class ImpactPhysics
    {
        public class Answer
        {
            public double[] Reach;
            public double Sigma, Top;
            public int[] Label;     // pieces by the formula alone
            public float Level(double x) => (float)(Math.Clamp(Math.Log(Math.Max(x / Sigma, 1e-4)), -6, 6) / 3);
        }

        readonly CellGraph g;
        readonly float[] samples;   // points inside every cell of the intact object
        readonly int perCell;
        readonly double[] factor;   // Cholesky factor of M + hK

        /// Once per object, and again after damage. A few milliseconds.
        public ImpactPhysics(CellGraph graph, float[] samplePoints, int cellsWhenIntact)
        {
            g = graph;
            samples = samplePoints;
            perCell = samples.Length / 3 / cellsWhenIntact;
            int n = g.N;
            factor = new double[n * n];
            for (int i = 0; i < n; i++) factor[i * n + i] = g.Volume[i];
            for (int e = 0; e < g.L; e++)
            {
                int u = g.U[e], v = g.V[e];
                double x = g.Xyz[3 * u] - g.Xyz[3 * v], y = g.Xyz[3 * u + 1] - g.Xyz[3 * v + 1], z = g.Xyz[3 * u + 2] - g.Xyz[3 * v + 2];
                double w = g.Area[e] / Math.Sqrt(x * x + y * y + z * z) / 30;
                factor[u * n + u] += w; factor[v * n + v] += w;
                factor[u * n + v] -= w; factor[v * n + u] -= w;
            }
            for (int j = 0; j < n; j++)
                for (int i = j; i < n; i++)
                {
                    double sum = factor[i * n + j];
                    for (int k = 0; k < j; k++) sum -= factor[i * n + k] * factor[j * n + k];
                    factor[i * n + j] = i == j ? Math.Sqrt(sum) : sum / factor[j * n + j];
                }
        }

        public Answer Hit(float hx, float hy, float hz, float sigma)
        {
            int n = g.N;
            var r = new double[n];
            for (int i = 0; i < n; i++)
            {
                int inside = 0, first = g.Original[i] * perCell;
                for (int k = first; k < first + perCell; k++)
                {
                    float x = samples[3 * k] - hx, y = samples[3 * k + 1] - hy, z = samples[3 * k + 2] - hz;
                    if (x * x + y * y + z * z < .0025f) inside++;
                }
                r[i] = g.Volume[i] * (double)inside / perCell;
            }
            for (int i = 0; i < n; i++)
            {
                for (int k = 0; k < i; k++) r[i] -= factor[i * n + k] * r[k];
                r[i] /= factor[i * n + i];
            }
            for (int i = n - 1; i >= 0; i--)
            {
                for (int k = i + 1; k < n; k++) r[i] -= factor[k * n + i] * r[k];
                r[i] /= factor[i * n + i];
            }
            var broken = new bool[g.L];
            for (int e = 0; e < g.L; e++) broken[e] = Math.Abs(r[g.U[e]] - r[g.V[e]]) > sigma;
            double top = 1e-12;
            foreach (double x in r) top = Math.Max(top, x);
            return new Answer { Reach = r, Sigma = sigma, Top = top, Label = Fragments.Components(g, broken) };
        }
    }

    public static class Fragments
    {
        /// Network outputs to pieces: draw the hole first, then group what fell out of it.
        /// The hole is every cell cut off from the main part by links that break with probability
        /// above `cut`. Returns a piece number per cell; 0 is the part that stays.
        /// Same steps as night_score.py with --outline link.
        public static int[] FromNetwork(CellGraph g, float[] link, float cut, float join, float posWeight)
        {
            // Training with weight w multiplied the odds of "broken" by w. Take that back out.
            float edge = (float)Math.Log(cut / (1 - cut)), shift = (float)Math.Log(posWeight);
            var broken = new bool[g.L];
            var hold = new float[g.L];
            for (int e = 0; e < g.L; e++) { hold[e] = shift - link[e]; broken[e] = -hold[e] > edge; }
            int[] rough = Components(g, broken);
            var loose = new bool[g.N];
            for (int i = 0; i < g.N; i++) loose[i] = rough[i] != 0;
            int[] group = Join(g, hold, loose, join);
            for (int e = 0; e < g.L; e++)
            {
                bool a = loose[g.U[e]], b = loose[g.V[e]];
                broken[e] = a != b || (a && group[g.U[e]] != group[g.V[e]]);
            }
            return Components(g, broken);
        }

        /// The common game trick (baseline B2, radius_groups in validate_rules.py).
        public static int[] FromRadius(CellGraph g, float hx, float hy, float hz, float strength)
        {
            var distance = new float[g.N];
            var order = new int[g.N];
            float total = 0;
            for (int i = 0; i < g.N; i++)
            {
                float x = g.Xyz[3 * i] - hx, y = g.Xyz[3 * i + 1] - hy, z = g.Xyz[3 * i + 2] - hz;
                distance[i] = (float)Math.Sqrt(x * x + y * y + z * z);
                order[i] = i;
                total += g.Volume[i];
            }
            Array.Sort((float[])distance.Clone(), order);
            float share = 0, best = strength, radius = -1;
            foreach (int i in order)
            {
                share += g.Volume[i] / total;
                if (Math.Abs(share - strength) < best) { best = Math.Abs(share - strength); radius = distance[i]; }
            }
            int Zone(int i) => distance[i] <= radius / 2 ? 2 : distance[i] <= radius ? 1 : 0;
            var broken = new bool[g.L];
            for (int e = 0; e < g.L; e++) broken[e] = Zone(g.U[e]) != Zone(g.V[e]);
            return Components(g, broken);
        }

        /// Join loose cells pair by pair, strongest average bond first, until no bond beats the limit.
        static int[] Join(CellGraph g, float[] hold, bool[] loose, float limit)
        {
            var group = new int[g.N];
            var bonds = new Dictionary<int, float[]>[g.N];   // group -> neighbour -> (score x area, area)
            for (int i = 0; i < g.N; i++) { group[i] = i; bonds[i] = new Dictionary<int, float[]>(); }
            for (int e = 0; e < g.L; e++)
            {
                if (!loose[g.U[e]] || !loose[g.V[e]]) continue;
                var bond = new[] { hold[e] * g.Area[e], g.Area[e] };
                bonds[g.U[e]][g.V[e]] = bond;                // both ends share one record
                bonds[g.V[e]][g.U[e]] = bond;
            }
            while (true)
            {
                int a = -1, b = -1;
                float best = limit;
                for (int i = 0; i < g.N; i++)
                    foreach (var pair in bonds[i])
                        if (pair.Key > i && pair.Value[0] / pair.Value[1] > best)
                        { best = pair.Value[0] / pair.Value[1]; a = i; b = pair.Key; }
                if (a < 0) return group;
                for (int i = 0; i < g.N; i++) if (group[i] == b) group[i] = a;
                bonds[a].Remove(b);
                foreach (var pair in bonds[b])
                {
                    if (pair.Key == a) continue;
                    bonds[pair.Key].Remove(b);
                    if (bonds[a].TryGetValue(pair.Key, out var bond))
                    { bond[0] += pair.Value[0]; bond[1] += pair.Value[1]; }
                    else { bonds[a][pair.Key] = pair.Value; bonds[pair.Key][a] = pair.Value; }
                }
                bonds[b].Clear();
            }
        }

        /// Cells still connected by unbroken links form one piece. Largest volume first.
        public static int[] Components(CellGraph g, bool[] broken)
        {
            var parent = new int[g.N];
            for (int i = 0; i < g.N; i++) parent[i] = i;
            int Find(int i) { while (parent[i] != i) i = parent[i] = parent[parent[i]]; return i; }
            for (int e = 0; e < g.L; e++)
                if (!broken[e])
                {
                    int a = Find(g.U[e]), b = Find(g.V[e]);
                    parent[Math.Max(a, b)] = Math.Min(a, b);
                }
            var size = new double[g.N];
            for (int i = 0; i < g.N; i++) size[Find(i)] += g.Volume[i];
            var roots = new List<int>();
            for (int i = 0; i < g.N; i++) if (Find(i) == i) roots.Add(i);
            roots.Sort((a, b) => size[a] != size[b] ? size[b].CompareTo(size[a]) : a.CompareTo(b));
            var number = new int[g.N];
            for (int k = 0; k < roots.Count; k++) number[roots[k]] = k;
            var label = new int[g.N];
            for (int i = 0; i < g.N; i++) label[i] = number[Find(i)];
            return label;
        }
    }
}
