// Menu: RIFT > Build demo scene. Makes the scene so nothing has to be wired by hand.

using System.Linq;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Rift
{
    public static class RiftDemoSetup
    {
        const string Generated = "Assets/RiftDemo/Generated", Models = "Assets/RiftDemo/Models";

        [MenuItem("RIFT/Build demo scene")]
        static void Build()
        {
            var objects = AssetDatabase.FindAssets("object_ t:TextAsset", new[] { Generated })
                .Select(AssetDatabase.GUIDToAssetPath).OrderBy(p => p)
                .Select(AssetDatabase.LoadAssetAtPath<TextAsset>).ToArray();
            if (objects.Length == 0 || !AssetDatabase.IsValidFolder(Models))
            {
                EditorUtility.DisplayDialog("RIFT", "Ship a model first (Ship_Model.cmd), and copy the object files into " + Generated + ".", "OK");
                return;
            }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
            var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
            floor.transform.localScale = Vector3.one * 6;
            floor.GetComponent<MeshRenderer>().sharedMaterial = Paint("Floor", new Color(.78f, .77f, .75f));
            var demo = new GameObject("RIFT demo").AddComponent<RiftDemo>();
            FindModels(demo);
            demo.objects = objects;
            demo.standing = Paint("Concrete", new Color(.55f, .54f, .52f));
            demo.looseNetwork = Paint("Loose RIFT", new Color(.86f, .40f, .20f));
            demo.looseRule = Paint("Loose rule", new Color(.25f, .50f, .62f));
            EditorSceneManager.SaveScene(scene, "Assets/RiftDemo/RiftDemo.unity");
            Debug.Log("[RIFT] Demo scene ready. Press Play.");
        }

        /// Every .onnx in the Models folder that has its .json beside it, oldest first.
        public static void FindModels(RiftDemo demo)
        {
            var found = AssetDatabase.FindAssets("t:ModelAsset", new[] { Models }).Select(AssetDatabase.GUIDToAssetPath)
                .Where(p => System.IO.File.Exists(System.IO.Path.ChangeExtension(p, ".json")))
                .OrderBy(System.IO.File.GetLastWriteTime).ToArray();
            demo.models = found.Select(AssetDatabase.LoadAssetAtPath<ModelAsset>).ToArray();
            demo.shapeModels = found.Select(p => AssetDatabase.LoadAssetAtPath<ModelAsset>(p.Replace(".onnx", "_shape.onnx"))).ToArray();
            demo.settings = found.Select(p => AssetDatabase.LoadAssetAtPath<TextAsset>(System.IO.Path.ChangeExtension(p, ".json"))).ToArray();
            EditorUtility.SetDirty(demo);
            Debug.Log($"[RIFT] {found.Length} models: {string.Join(", ", demo.models.Select(m => m.name))}");
        }

        static Material Paint(string name, Color colour)
        {
            string path = Generated + "/" + name + ".mat";
            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                material = new Material(Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard"));
                AssetDatabase.CreateAsset(material, path);
            }
            material.color = colour;
            EditorUtility.SetDirty(material);
            return material;
        }
    }

    /// Drop a model into the Models folder and the open demo scene picks it up by itself.
    class RiftModelWatcher : AssetPostprocessor
    {
        static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
        {
            if (!imported.Concat(deleted).Any(p => p.StartsWith("Assets/RiftDemo/Models/"))) return;
            var demo = Object.FindFirstObjectByType<RiftDemo>();
            if (demo != null && !Application.isPlaying) RiftDemoSetup.FindModels(demo);
        }
    }
}
