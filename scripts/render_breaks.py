"""Render one impact as a still or a falling clip: teacher, radius rule and RIFT on the same hit.

Reads a small .npz written by compare_breaks.py (cell labels per method), rebuilds the pieces with
cell_meshes.py, joins the cells of each fragment, and lets Blender's rigid bodies drop them.
Needs the bpy package (Blender as a Python module). Offline pictures only, not the game demo.

    python scripts/render_breaks.py outputs/visuals/00012_h03_s5.npz --panel teacher --frame 14
"""
import argparse
import math
from pathlib import Path

import bpy
import mathutils
import numpy as np

from cell_meshes import cell_meshes

COLOURS = [(.86, .36, .16), (.95, .62, .18), (.20, .50, .62), (.55, .30, .50), (.42, .58, .30), (.75, .22, .28)]


def material(name, colour, rough=.85):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes["Principled BSDF"]
    n.inputs["Base Color"].default_value = (*colour, 1)
    n.inputs["Roughness"].default_value = rough
    return m


def add_mesh(name, verts, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.materials.append(mat)
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ob)
    return ob


def build(npz, panel, push, standing):
    d = np.load(npz)
    labels, hit = d[panel], d["hit_m"]
    pieces, _ = cell_meshes(int(d["shape_id"]))
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # our y is up, Blender's z is up
    low = min(v[:, 1].min() for v, _ in pieces)
    lift = 0. if standing else 1.6                               # slabs are shown as a raised floor
    move = lambda v: (v - [0, low, 0]) @ turn.T + [0, 0, lift]
    hit = move(hit[None])[0]
    normal = turn @ d["hit_normal"]
    concrete = material("concrete", (.52, .51, .49))
    paints = [material(f"piece{i}", c) for i, c in enumerate(COLOURS)]
    scene = bpy.context.scene
    bpy.ops.rigidbody.world_add()
    scene.rigidbody_world.enabled = True
    bodies = []
    for lab in np.unique(labels):
        vs, fs, count = [], [], 0
        for i in np.flatnonzero(labels == lab):
            v, f = pieces[i]
            vs.append(move(v)); fs.append(f + count); count += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        centre = v.mean(0)
        ob = add_mesh(f"fragment{lab}", v - centre, f, concrete if lab == 0 else paints[(lab - 1) % len(paints)])
        ob.location = centre
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bpy.ops.rigidbody.object_add(type="PASSIVE" if lab == 0 else "ACTIVE")
        ob.rigid_body.collision_shape = "MESH" if lab == 0 else "CONVEX_HULL"
        ob.rigid_body.collision_margin = .001
        ob.rigid_body.friction = .8
        ob.rigid_body.mass = max(.1, 2400 * float(d["volume_m3"][labels == lab].sum()))
        ob.select_set(False)
        if lab != 0:
            bodies.append((ob, centre))
    # Two animated frames give each loose piece its starting speed: away from the hit, along the shot.
    for ob, centre in bodies:
        away = centre - hit
        far = np.linalg.norm(away) + .15
        speed = push * (-normal * 1. + .5 * away / far) / (1 + 2 * far)
        ob.rigid_body.kinematic = True
        ob.keyframe_insert("rigid_body.kinematic", frame=1)
        ob.keyframe_insert("location", frame=1)
        ob.location = mathutils.Vector(centre + speed * 2 / 24)
        ob.keyframe_insert("location", frame=3)
        ob.rigid_body.kinematic = False
        ob.keyframe_insert("rigid_body.kinematic", frame=4)
    bpy.ops.mesh.primitive_plane_add(size=60)
    floor = bpy.context.object
    floor.data.materials.append(material("floor", (.80, .79, .77)))
    bpy.ops.rigidbody.object_add(type="PASSIVE")
    size = np.ptp(np.concatenate([move(v) for v, _ in pieces]), axis=0)
    middle = np.concatenate([move(v) for v, _ in pieces]).mean(0)
    return middle, size, hit, normal


def camera_and_light(middle, size, normal, standing, args):
    scene = bpy.context.scene
    side = np.array([normal[0], normal[1], 0]) if abs(normal[2]) < .7 else np.array([0, -1., 0])
    side /= np.linalg.norm(side)
    # For a wall, look from the far side, where the pieces come out.
    side = -side if standing else side
    across = np.array([-side[1], side[0], 0])
    reach = max(size[:2].max(), size[2] * 1.5) * args.zoom
    where = middle + side * reach * 1.45 + across * reach * .75 + [0, 0, reach * (.35 if standing else .75)]
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location = where
    look = mathutils.Vector(middle + [0, 0, -size[2] * .08 if standing else -.35]) - cam.location
    cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 42
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy, sun.data.angle = 3.2, .12
    aim = mathutils.Vector(-side * .8 - across * .5 + [0, 0, -1.1])
    sun.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (.86, .90, .95, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = .75


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", type=Path)
    p.add_argument("--panel", default="teacher")
    p.add_argument("--frame", type=int, default=0, help="render this frame only")
    p.add_argument("--frames", type=int, default=0, help="render a clip of this many frames")
    p.add_argument("--push", type=float, default=2.5, help="starting speed of the pieces, m/s")
    p.add_argument("--size", default="960x640")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--zoom", type=float, default=1.)
    p.add_argument("--slab", action="store_true", help="show the shape as a raised floor")
    args = p.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    middle, size, _, normal = build(args.npz, args.panel, args.push, not args.slab)
    camera_and_light(middle, size, normal, not args.slab, args)
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising = args.samples, True
    scene.cycles.max_bounces = 3
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "AgX"
    scene.render.resolution_x, scene.render.resolution_y = map(int, args.size.split("x"))
    scene.render.fps = 24
    scene.frame_end = max(args.frames, args.frame, 2)
    scene.rigidbody_world.point_cache.frame_end = scene.frame_end
    scene.rigidbody_world.substeps_per_frame = 20
    base = args.npz.with_suffix("")
    for frame in range(1, scene.frame_end + 1):       # the physics must be stepped in order
        scene.frame_set(frame)
        if args.frames or frame == args.frame:
            scene.render.image_settings.file_format = "PNG"
            scene.render.filepath = str(base.parent / f"{base.name}_{args.panel}_{frame:03d}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
