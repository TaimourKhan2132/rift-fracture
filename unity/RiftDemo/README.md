# RIFT live demo (Unity)

Two copies of the same object take the same shot. Left: RIFT. Right: the radius rule. An on-screen timer shows the cost of each decision.

## Set up (about 5 minutes)

1. In the Unity project (`RIFT-K1`, Unity 6.6 with Sentis 2.6), copy this whole folder to `Assets/RiftDemo`.
2. Make a folder `Assets/RiftDemo/Generated` and copy the files from `outputs/unity/` into it: `rift_model.onnx` and the `object_*.json` files.
3. Wait for Unity to finish importing. The Console must show no red errors.
4. Menu bar: **RIFT > Build demo scene**. Then press Play.

`python scripts/export_unity.py --model outputs/night/h_wall_att/model.pt --ids 12,20,28,43,59,103` makes those files.

The scripts were compiled and their core checked outside Unity. They have not been run inside Unity yet.

## Controls

| Input | Action |
|---|---|
| Left click | Shoot. Both copies take the same hit |
| 1 to 6 | Strength, 2% to 12% |
| R | Repair |
| N | Next object |
| Right mouse, scroll | Look around, zoom |

## What each file does

- `RiftCore.cs`: hit to network inputs, and network outputs to pieces. No Unity code, so `scripts/check_unity_core.py` can compile it and compare it with Python.
- `RiftObject.cs`: builds the 256 pieces, runs the network with Sentis on the CPU (decision D4), and hands loose pieces to Unity's physics.
- `RiftDemo.cs`: camera, shooting and the on-screen text.
- `Editor/RiftDemoSetup.cs`: the menu item that builds the scene.

## Limits

- The exported model never saw a wall or a slab in training (`h_wall_att`: pillars and L-corners only), so every object in the demo is a new kind of shape for it.
- The part that stays is fixed in place, even when nothing holds it up any more.
- The first hit uses the task RIFT was trained on. Later hits run on the damaged object, which it was **not** trained on. That is research question 3 and is still open.
- Hit direction only pushes the debris. It never changes what breaks (decision D2).
