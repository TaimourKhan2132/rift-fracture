// The demo scene: the same shot on two copies of the same object. Left: RIFT. Right: radius rule.
//
// Left click: shoot either copy. 1-6: strength (2% to 12%). R: repair. N: next object.
// M: next model. Every model in Assets/RiftDemo/Models is listed.
// Right mouse: orbit. Scroll: zoom.

using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.InputSystem;

namespace Rift
{
    public class RiftDemo : MonoBehaviour
    {
        public ModelAsset[] models, shapeModels;    // the per-hit and the per-object half of every model
        public TextAsset[] settings;    // one per model, same order
        public TextAsset[] objects;
        public Material standing, looseNetwork, looseRule;
        public float gap = 1.5f, speed = 6f;

        readonly List<RiftObject> pair = new List<RiftObject>();
        int current, level = 3, chosen;
        float yaw = 25f, pitch = 15f, distance = 12f;
        Vector3 middle;
        GUIStyle style;

        void Start()
        {
            chosen = models.Length - 1;
            Load(0);
        }

        void Load(int index)
        {
            foreach (var old in pair) Destroy(old.gameObject);
            pair.Clear();
            current = index;
            float width = 0, height = 0;
            for (int side = 0; side < 2; side++)
            {
                var holder = new GameObject(side == 0 ? "RIFT" : "Radius rule");
                var item = holder.AddComponent<RiftObject>();
                item.method = side == 0 ? Method.Network : Method.RadiusRule;
                item.Build(objects[index], models[chosen], shapeModels[chosen], settings[chosen], standing, side == 0 ? looseNetwork : looseRule);
                var bounds = new Bounds();
                bool first = true;
                foreach (var r in holder.GetComponentsInChildren<MeshRenderer>())
                {
                    if (first) { bounds = r.bounds; first = false; } else bounds.Encapsulate(r.bounds);
                }
                if (bounds.size.y < bounds.size.z)
                {
                    // A floor slab: stand it up like a wall panel so both copies are easy to see and shoot.
                    // The network never sees orientation, so this cannot change its answer.
                    holder.transform.rotation = Quaternion.Euler(-90, 0, 0);
                    bounds = new Bounds();
                    first = true;
                    foreach (var r in holder.GetComponentsInChildren<MeshRenderer>())
                    {
                        if (first) { bounds = r.bounds; first = false; } else bounds.Encapsulate(r.bounds);
                    }
                }
                width = bounds.size.x;
                height = bounds.size.y;
                float x = (side == 0 ? -1 : 1) * (width + gap) / 2;
                holder.transform.position += new Vector3(x - bounds.center.x, .02f - bounds.min.y, -bounds.center.z);
                pair.Add(item);
            }
            middle = new Vector3(0, height / 2, 0);
            distance = Mathf.Max(2 * width + gap, 2 * height) * 1.1f;
        }

        void Update()
        {
            var mouse = Mouse.current;
            var keys = Keyboard.current;
            if (mouse == null || keys == null) return;
            if (mouse.rightButton.isPressed)
            {
                Vector2 move = mouse.delta.ReadValue();
                yaw += move.x * .2f;
                pitch = Mathf.Clamp(pitch - move.y * .2f, -5f, 80f);
            }
            distance = Mathf.Clamp(distance * (1f - Mathf.Clamp(mouse.scroll.ReadValue().y, -1f, 1f) * .1f), 2f, 60f);
            var view = Camera.main;
            var turn = Quaternion.Euler(pitch, yaw, 0);
            view.transform.SetPositionAndRotation(middle - turn * Vector3.forward * distance, turn);

            var digits = new[] { keys.digit1Key, keys.digit2Key, keys.digit3Key, keys.digit4Key, keys.digit5Key, keys.digit6Key };
            for (int k = 0; k < digits.Length; k++) if (digits[k].wasPressedThisFrame) level = k + 1;
            if (keys.rKey.wasPressedThisFrame) foreach (var item in pair) item.Restore();
            if (keys.mKey.wasPressedThisFrame) { chosen = (chosen + 1) % models.Length; Load(current); return; }
            if (keys.nKey.wasPressedThisFrame) { Load((current + 1) % objects.Length); return; }
            if (mouse.leftButton.wasPressedThisFrame &&
                Physics.Raycast(view.ScreenPointToRay(mouse.position.ReadValue()), out RaycastHit hit))
            {
                var target = hit.collider.GetComponentInParent<RiftObject>();
                if (target == null) return;                     // floor or debris
                Vector3 point = target.transform.InverseTransformPoint(hit.point);
                Vector3 shot = target.transform.InverseTransformDirection(view.transform.forward);
                foreach (var item in pair) item.Hit(point, shot, .02f * level, speed);
            }
        }

        void OnGUI()
        {
            if (pair.Count < 2) return;
            if (style == null) style = new GUIStyle(GUI.skin.label) { fontSize = 20, fontStyle = FontStyle.Bold };
            style.normal.textColor = Color.black;
            float half = Screen.width / 2f;
            GUI.Label(new Rect(20, 14, half, 60), $"RIFT {models[chosen].name}\n{pair[0].LastPieces} pieces, {pair[0].LastMilliseconds:F1} ms", style);
            GUI.Label(new Rect(half + 20, 14, half, 60), $"Radius rule\n{pair[1].LastPieces} pieces, {pair[1].LastMilliseconds:F1} ms", style);
            GUI.Label(new Rect(20, Screen.height - 40, Screen.width, 30),
                      $"Strength {2 * level}%   |   click: shoot   1-6: strength   R: repair   N: next object   M: next model   right mouse: look", style);
        }
    }
}
