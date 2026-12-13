"""Export for Unreal Engine: one skeletal mesh and one animation per dancer, in centimetres,
with only the real bones (controls are baked away), then re-import everything to verify it.

blender -b <sugar_push.blend> --python export_unreal.py -- <folder>
"""
import os
import sys

import bpy
from mathutils import Matrix, Vector

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
LAST = 145                      # one seamless 6-count loop: frame 145 = frame 1
CM = Matrix.Scale(100, 4)


def clean_skeleton(src):
    arm = src.data.copy()
    ob = bpy.data.objects.new("Armature", arm)          # Unreal drops an object with this name, so "root" stays the root bone
    bpy.context.scene.collection.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    for c in arm.collections:
        c.is_visible = True
    bpy.ops.object.mode_set(mode="EDIT")
    for b in list(arm.edit_bones):
        if not b.use_deform and b.name != "root":
            arm.edit_bones.remove(b)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.transform(CM)
    for pb in ob.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return ob


def bake(src, dst, name):
    S = bpy.context.scene
    act = bpy.data.actions.new(name)
    dst.animation_data_create()
    dst.animation_data.action = act
    order = sorted(dst.pose.bones, key=lambda p: len(p.parent_recursive))
    last = {}
    for f in range(1, LAST + 1):
        S.frame_set(f)
        ev = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
        M = {}
        for pb in order:
            m = ev.pose.bones[pb.name].matrix.copy()
            m.translation *= 100
            M[pb.name] = m
        for pb in order:
            rest = pb.bone.matrix_local
            if pb.parent:
                basis = (pb.parent.bone.matrix_local.inverted() @ rest).inverted() @ (M[pb.parent.name].inverted() @ M[pb.name])
            else:
                basis = rest.inverted() @ M[pb.name]
            loc, q, _ = basis.decompose()
            if pb.name in last and last[pb.name].dot(q) < 0:
                q = -q
            last[pb.name] = q.copy()
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if pb.name in ("root", "pelvis"):
                pb.location = loc
                pb.keyframe_insert("location", frame=f)


def export(path, objs, anim):
    S = bpy.context.scene
    S.unit_settings.system, S.unit_settings.scale_length = "METRIC", .01
    S.frame_start, S.frame_end = 1, LAST
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"ARMATURE", "MESH"}, add_leaf_bones=False,
                             bake_anim=anim, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                             bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0, mesh_smooth_type="FACE",
                             use_armature_deform_only=False, apply_unit_scale=True, apply_scale_options="FBX_SCALE_NONE")
    S.unit_settings.scale_length = 1.0
    print("EXPORT", os.path.basename(path), round(os.path.getsize(path) / 1e6, 1), "MB")


def main():
    os.makedirs(OUT, exist_ok=True)
    S = bpy.context.scene
    truth = {}
    for who in ("Leader", "Follower"):
        src = bpy.data.objects[who + "_Rig"]
        for f in (1, 61, 73, 110):
            S.frame_set(f)
            ev = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
            truth[who, f] = {b: ev.pose.bones[b].matrix.translation * 100 for b in ("head", "hand_l", "foot_r", "index_03_r", "calf_l")}
    # meshes: one shared body, or one per dancer when they differ (human.py)
    bodies = {w: bpy.data.objects[w + "_Body"] for w in ("Leader", "Follower")}
    same = len(bodies["Leader"].data.vertices) == len(bodies["Follower"].data.vertices)
    meshes = {"SK_Dancer": "Leader"} if same else {"SK_Leader": "Leader", "SK_Follower": "Follower"}
    for name, who in meshes.items():
        sk = clean_skeleton(bpy.data.objects[who + "_Rig"])
        body = bodies[who].copy()
        body.data = bodies[who].data.copy()
        body.name = name
        body.data.transform(CM)
        S.collection.objects.link(body)
        body.parent = None                      # first: the stage turns the dancer, the mesh must not keep that turn
        body.matrix_basis = Matrix()
        body.parent = sk
        body.matrix_parent_inverse = Matrix()
        next(m for m in body.modifiers if m.type == "ARMATURE").object = sk
        export(os.path.join(OUT, name + ".fbx"), [sk, body], False)
        bpy.data.objects.remove(body)
        bpy.data.objects.remove(sk)
    # animations
    for who in ("Leader", "Follower"):
        sk = clean_skeleton(bpy.data.objects[who + "_Rig"])
        bake(bpy.data.objects[who + "_Rig"], sk, "A_SugarPush_" + who)
        export(os.path.join(OUT, f"A_SugarPush_{who}.fbx"), [sk], True)
        bpy.data.objects.remove(sk)

    # ---- verification: read the files back as a stranger would
    for fn in (*meshes, "A_SugarPush_Leader", "A_SugarPush_Follower"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30
        bpy.ops.import_scene.fbx(filepath=os.path.join(OUT, fn + ".fbx"), ignore_leaf_bones=False)
        rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        bones = rig.data.bones
        stray = [b.name for b in bones if b.name.startswith(("CTRL", "TGT"))]
        print("VERIFY", fn, "| bones", len(bones), "| root:", [b.name for b in bones if not b.parent], "| leftover controls", len(stray))
        for m in meshes:
            hs = [(m.matrix_world @ v.co).z for v in m.data.vertices]
            print("   height", round(max(hs) - min(hs), 3), "m | materials", [x.name for x in m.data.materials], "| UV", len(m.data.uv_layers),
                  "| max influences", max(len(v.groups) for v in m.data.vertices), "| unweighted", sum(not v.groups for v in m.data.vertices))
            # does the surface sit around its own bones? (a turned mesh looks fine at rest, then tears when it moves)
            far = []
            for g in ("hand_l", "hand_r", "foot_l", "foot_r", "head", "calf_l"):
                i = m.vertex_groups[g].index
                vs = [(m.matrix_world @ v.co, q.weight) for v in m.data.vertices for q in v.groups if q.group == i and q.weight > .5]
                b = bones[g]
                far.append((sum((c * w for c, w in vs), Vector()) / sum(w for _, w in vs) - rig.matrix_world @ ((b.head_local + b.tail_local) / 2)).length)
            print("   skin to bone, worst:", round(max(far) * 100, 1), "cm", "OK" if max(far) < .12 else "<<< MESH AND SKELETON DO NOT LINE UP")
        if fn.startswith("A_"):
            who = fn.split("_")[-1]
            act = rig.animation_data.action
            off = act.frame_range[0] - 1
            worst = 0
            for (w, f), pts in truth.items():
                if w != who:
                    continue
                bpy.context.scene.frame_set(int(f + off))
                for b, p in pts.items():
                    q = rig.matrix_world @ rig.pose.bones[b].matrix.translation
                    worst = max(worst, (Vector(q) * 100 - p).length)
            print("   frames", tuple(act.frame_range), "| worst joint error vs Blender original:", round(worst, 3), "cm")


main()
