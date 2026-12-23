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
        const string Generated = "Assets/RiftDemo/Generated";

        [MenuItem("RIFT/Build demo scene")]
        static void Build()
        {
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(Generated + "/rift_model.onnx");
            var objects = AssetDatabase.FindAssets("object_ t:TextAsset", new[] { Generated })
                .Select(AssetDatabase.GUIDToAssetPath).OrderBy(p => p)
                .Select(AssetDatabase.LoadAssetAtPath<TextAsset>).ToArray();
            if (model == null || objects.Length == 0)
            {
                EditorUtility.DisplayDialog("RIFT", "Copy the files from outputs/unity into " + Generated + " first.", "OK");
                return;
            }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
            var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
            floor.transform.localScale = Vector3.one * 6;
            floor.GetComponent<MeshRenderer>().sharedMaterial = Paint("Floor", new Color(.78f, .77f, .75f));
            var demo = new GameObject("RIFT demo").AddComponent<RiftDemo>();
            demo.model = model;
            demo.objects = objects;
            demo.standing = Paint("Concrete", new Color(.55f, .54f, .52f));
            demo.looseNetwork = Paint("Loose RIFT", new Color(.86f, .40f, .20f));
            demo.looseRule = Paint("Loose rule", new Color(.25f, .50f, .62f));
            EditorSceneManager.SaveScene(scene, "Assets/RiftDemo/RiftDemo.unity");
            Debug.Log("[RIFT] Demo scene ready. Press Play.");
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
}
