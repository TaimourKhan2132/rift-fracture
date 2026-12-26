# RIFT live demo (Unity)

Two copies of the same object take the same shot. Left: RIFT. Right: the radius rule. An on-screen timer shows the cost of each decision.

## Set up (about 5 minutes)

1. Drag a trained `model.pt` onto `Ship_Model.cmd`. If the `RIFT-K1` project (Unity 6.6 with Sentis 2.6) is beside this folder, it copies in the scripts, the objects and the model.
2. Open the project in Unity and wait for the import. The Console must show no red errors.
3. Menu bar: **RIFT > Build demo scene**. Then press Play.

Next models: drag them onto `Ship_Model.cmd` too. The open demo scene picks them up, and M switches between them.

By hand: copy this folder to `Assets/RiftDemo`, then `python scripts/export_unity.py --unity <project>` for the objects and `python scripts/ship_model.py <model.pt> --unity <project>` for a model.

The scripts were compiled and their core checked outside Unity. They have not been run inside Unity yet.

## Controls

| Input | Action |
|---|---|
| Left click | Shoot. Both copies take the same hit |
| 1 to 6 | Strength, 2% to 12% |
| R | Repair |
| N | Next object |
| M | Next model |
| Right mouse, scroll | Look around, zoom |

## What each file does

- `RiftCore.cs`: hit to network inputs, and network outputs to pieces. No Unity code, so `scripts/check_unity_core.py` can compile it and compare it with Python.
- `RiftObject.cs`: builds the 256 pieces, runs the network with Sentis on the CPU (decision D4), and hands loose pieces to Unity's physics.
- `RiftDemo.cs`: camera, shooting and the on-screen text.
- `Editor/RiftDemoSetup.cs`: the menu item that builds the scene.

## Limits

- The walls (12, 20, 28) were used in training. The slabs (43, 59, 103) were not. Say which one you are showing.
- The part that stays is fixed in place, even when nothing holds it up any more.
- The first hit uses the task RIFT was trained on. Later hits run on the damaged object, which it was **not** trained on. That is research question 3 and is still open.
- Hit direction only pushes the debris. It never changes what breaks (decision D2).
