// One breakable object: builds its 256 pieces, and on a hit asks the network (or the radius
// rule) which pieces come loose. Unity's own physics then drops them.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Unity.InferenceEngine;
using UnityEngine;

namespace Rift
{
    public enum Method { Network, RadiusRule }

    public class RiftObject : MonoBehaviour
    {
        // Field names match export_unity.py.
        [Serializable]
        class ObjectFile
        {
            public int id, cells;
            public float scale;
            public float[] offset, xyz, volume, area, vertices, samples, sigma;
            public int[] u, v, vertexStart;
        }

        /// Written by ship_model.py beside every model: how to read its answers.
        [Serializable]
        class ModelFile
        {
            public string name;
            public bool physics;
            public float posWeight, cut, join;
        }

        public Method method;
        public double LastMilliseconds { get; private set; }
        public int LastPieces { get; private set; }

        const float Density = 2400f;   // concrete, kg per cubic metre
        ObjectFile file;
        CellGraph graph;               // the cells still standing
        GameObject[] cells;
        Worker worker, shapeWorker;    // shapeWorker runs once per object, worker once per hit
        Tensor<float> heed;            // its answer: how much every cell heeds every other
        ModelFile how;
        ImpactPhysics impact;          // rebuilt whenever the object changes
        Material standing, loose;
        readonly List<GameObject> debris = new List<GameObject>();

        public void Build(TextAsset json, ModelAsset model, ModelAsset shapeModel, TextAsset settings, Material standingMaterial, Material looseMaterial)
        {
            file = JsonUtility.FromJson<ObjectFile>(json.text);
            standing = standingMaterial;
            loose = looseMaterial;
            // CPU backend: correct on every machine we tested (decision D4), and small graphs are fastest there.
            if (method == Method.Network)
            {
                how = JsonUtility.FromJson<ModelFile>(settings.text);
                worker = new Worker(ModelLoader.Load(model), BackendType.CPU);
                shapeWorker = new Worker(ModelLoader.Load(shapeModel), BackendType.CPU);
            }
            cells = new GameObject[file.cells];
            for (int i = 0; i < file.cells; i++)
            {
                int start = file.vertexStart[i], count = file.vertexStart[i + 1] - start;
                var corners = new Vector3[count];
                var order = new int[count];
                for (int k = 0; k < count; k++)
                {
                    int p = 3 * (start + k);
                    corners[k] = new Vector3(file.vertices[p], file.vertices[p + 1], file.vertices[p + 2]);
                    order[k] = k;
                }
                var mesh = new Mesh { vertices = corners, triangles = order };
                mesh.RecalculateNormals();
                mesh.RecalculateBounds();
                var cell = new GameObject("cell " + i);
                cell.transform.SetParent(transform, false);
                cell.AddComponent<MeshFilter>().sharedMesh = mesh;
                cell.AddComponent<MeshRenderer>();
                var hull = cell.AddComponent<MeshCollider>();
                hull.sharedMesh = mesh;
                hull.convex = true;
                cells[i] = cell;
            }
            Restore();
            if (method == Method.Network) Pieces(Vector3.zero, .06f);  // the first run is slow: do it now, not on the first shot
        }

        /// Undo all damage.
        public void Restore()
        {
            foreach (var cell in cells)
            {
                cell.transform.SetParent(transform, false);
                cell.transform.localPosition = Vector3.zero;
                cell.transform.localRotation = Quaternion.identity;
                cell.GetComponent<MeshRenderer>().sharedMaterial = standing;
            }
            foreach (var piece in debris) Destroy(piece);
            debris.Clear();
            graph = new CellGraph
            {
                N = file.cells, L = file.u.Length, Xyz = file.xyz, Volume = file.volume,
                U = file.u, V = file.v, Area = file.area, Original = new int[file.cells]
            };
            for (int i = 0; i < file.cells; i++) graph.Original[i] = i;
            Changed();
            LastPieces = 0;
            LastMilliseconds = 0;
        }

        /// localPoint and localDirection are in this object's own space, so two copies can take the same hit.
        public void Hit(Vector3 localPoint, Vector3 localDirection, float strength, float speed)
        {
            if (graph.N < 8 || graph.L < 2) return;
            var hit = new Vector3((localPoint.x - file.offset[0]) / file.scale,
                                  (localPoint.y - file.offset[1]) / file.scale,
                                  (file.offset[2] - localPoint.z) / file.scale);   // z is mirrored in Unity
            var timer = Stopwatch.StartNew();
            int[] label = Pieces(hit, strength);
            LastMilliseconds = timer.Elapsed.TotalMilliseconds;

            var bodies = new Dictionary<int, Rigidbody>();
            Vector3 point = transform.TransformPoint(localPoint), shot = transform.TransformDirection(localDirection);
            for (int i = 0; i < graph.N; i++)
            {
                if (label[i] == 0) continue;
                if (!bodies.TryGetValue(label[i], out var body))
                {
                    var piece = new GameObject("piece " + label[i]);
                    piece.transform.SetPositionAndRotation(transform.position, transform.rotation);
                    body = piece.AddComponent<Rigidbody>();
                    body.mass = 0.01f;
                    body.maxDepenetrationVelocity = 1f;   // neighbours touch exactly: do not let them explode apart
                    bodies[label[i]] = body;
                    debris.Add(piece);
                }
                var cell = cells[graph.Original[i]];
                cell.transform.SetParent(body.transform, true);
                cell.GetComponent<MeshRenderer>().sharedMaterial = loose;
                body.mass += Density * graph.Volume[i] * file.scale * file.scale * file.scale;
            }
            foreach (var body in bodies.Values)
            {
                body.ResetCenterOfMass();
                // Direction only pushes the debris. It never decides what breaks (decision D2).
                Vector3 away = body.worldCenterOfMass - point;
                body.linearVelocity = speed * (shot + .5f * away.normalized) / (1f + 2f * away.magnitude);
            }
            LastPieces = bodies.Count;
            var keep = label;
            graph = graph.Keep(i => keep[i] == 0);
            Changed();
            if (method == Method.Network && graph.N >= 8 && graph.L >= 2) PrepareObject();   // now, so the next shot is fast
        }

        /// The object is different now: everything computed once per object must be computed again.
        void Changed()
        {
            impact = null;
            heed?.Dispose();
            heed = null;
        }

        void PrepareObject()
        {
            if (how.physics && impact == null) impact = new ImpactPhysics(graph, file.samples, file.cells);
            if (heed != null) return;
            using var pairs = new Tensor<float>(new TensorShape(graph.N, graph.N, 3), Inputs.Pairs(graph));
            shapeWorker.SetInput("pairs", pairs);
            shapeWorker.Schedule();
            var answer = shapeWorker.PeekOutput("heed") as Tensor<float>;
            heed = new Tensor<float>(answer.shape, answer.DownloadToArray());
        }

        int[] Pieces(Vector3 hit, float strength)
        {
            if (method == Method.RadiusRule) return Fragments.FromRadius(graph, hit.x, hit.y, hit.z, strength);
            PrepareObject();
            ImpactPhysics.Answer physics = null;
            if (how.physics)
            {
                int level = Mathf.Clamp(Mathf.RoundToInt(strength / .02f) - 1, 0, file.sigma.Length - 1);
                physics = impact.Hit(hit.x, hit.y, hit.z, file.sigma[level]);
            }
            var x = new Inputs(graph, hit.x, hit.y, hit.z, strength, physics);
            using var cell = new Tensor<float>(new TensorShape(graph.N, x.CellFeatures), x.Cell);
            using var near = new Tensor<float>(new TensorShape(graph.N, graph.N), x.Adjacency);
            using var link = new Tensor<float>(new TensorShape(graph.L, x.LinkFeatures), x.Link);
            using var u = new Tensor<int>(new TensorShape(graph.L), graph.U);
            using var v = new Tensor<int>(new TensorShape(graph.L), graph.V);
            worker.SetInput("cells", cell);
            worker.SetInput("adjacency", near);
            worker.SetInput("heed", heed);
            worker.SetInput("links", link);
            worker.SetInput("u", u);
            worker.SetInput("v", v);
            worker.Schedule();
            float[] broke = (worker.PeekOutput("link") as Tensor<float>).DownloadToArray();
            return Fragments.FromNetwork(graph, broke, how.cut, how.join, how.posWeight);
        }

        void OnDestroy()
        {
            worker?.Dispose();
            shapeWorker?.Dispose();
            heed?.Dispose();
            foreach (var piece in debris) if (piece != null) Destroy(piece);
        }
    }
}
