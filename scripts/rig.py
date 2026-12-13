"""Skeleton, skin weights, joint limits and animation controls.

blender -b <body.blend> --python rig.py -- <out.blend>

Deforming bones use Unreal's mannequin names. Local axes are the same everywhere:
  +X bends a joint forward (spine, hip, elbow, ankle up), so a knee bends with -X
  and fingers curl with -X.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from anatomy import *

FWD = Vector((0, -1, 0))
UP = Vector((0, 0, 1))
# a body that rests with bent elbows or knees (see human.py) overrides these
ARM_Z = (FWD, FWD)              # direction each half of the arm bends towards
PALM = .090                     # wrist to the middle of the grip
ELBOW_REST = KNEE_REST = 0.0    # degrees already bent in the rest pose


def mir(p, s):
    return Vector((p[0] * s, p[1], p[2]))


def suit_cuts(ob):
    """Clean straight edges for the bodysuit: neckline, wrists, ankles."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    geo = lambda: bm.verts[:] + bm.edges[:] + bm.faces[:]
    neck_p, neck_n = Vector((0, 0.0, 1.478)), Vector((0, .38, 1)).normalized()
    bmesh.ops.bisect_plane(bm, geom=geo(), plane_co=neck_p, plane_no=neck_n, dist=1e-5)
    bmesh.ops.bisect_plane(bm, geom=geo(), plane_co=(0, 0, .115), plane_no=(0, 0, 1), dist=1e-5)
    for s in (1, -1):
        p = mir(WRIST - FARM_DIR * .030, s)
        bmesh.ops.bisect_plane(bm, geom=geo(), plane_co=p, plane_no=mir(FARM_DIR, s), dist=1e-5)
    for f in bm.faces:
        c = f.calc_center_median()
        a = Vector((abs(c.x), c.y, c.z))
        skin = (c - neck_p).dot(neck_n) > 0 or c.z < .115 or (a.x > .4 and (a - Vector(WRIST - FARM_DIR * .030)).dot(Vector(FARM_DIR)) > 0)
        f.material_index = 0 if skin else 1
        f.smooth = True
    bm.to_mesh(ob.data)
    bm.free()
    # texture coordinates, so skin and fabric textures can be added later
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=.002)
    bpy.ops.object.mode_set(mode="OBJECT")


def material(name, rgb, rough, sss=0.0):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    if sss and "Subsurface Weight" in b.inputs:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Scale"].default_value = .01
    m.diffuse_color = (*rgb, 1)
    return m


def build_armature():
    arm = bpy.data.armatures.new("Dancer_Skeleton")
    ob = bpy.data.objects.new("Dancer_Rig", arm)
    bpy.context.collection.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    def bone(name, head, tail, parent=None, z=FWD, deform=True):
        b = eb.new(name)
        b.head, b.tail = Vector(head), Vector(tail)
        b.align_roll(Vector(z))
        if parent:
            b.parent = eb[parent]
        b.use_deform = deform
        return b

    bone("root", (0, 0, 0), (0, 0, .12), deform=False)
    S = SPINE
    bone("pelvis", S["pelvis"], S["spine_01"], "root")
    chain = ["spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head", "head_end"]
    par = "pelvis"
    for a, b in zip(chain, chain[1:]):
        bone(a, S[a], S[b], par)
        par = a
    for s, x in ((1, "_l"), (-1, "_r")):
        m = lambda p: mir(p, s)
        bone("clavicle" + x, m(CLAV), m(SHOULDER), "spine_05")
        bone("upperarm" + x, m(SHOULDER), m(ELBOW), "clavicle" + x, z=m(ARM_Z[0]))
        bone("upperarm_twist_01" + x, m(SHOULDER), m(SHOULDER + (ELBOW - SHOULDER) * .5), "upperarm" + x, z=m(ARM_Z[0]))
        bone("lowerarm" + x, m(ELBOW), m(WRIST), "upperarm" + x, z=m(ARM_Z[1]))
        bone("lowerarm_twist_01" + x, m(ELBOW + (WRIST - ELBOW) * .5), m(WRIST), "lowerarm" + x, z=m(ARM_Z[1]))
        N = m(HAND_N)
        bone("hand" + x, m(WRIST), m(WRIST + HAND_D * PALM), "lowerarm" + x, z=N)
        for f, pts in FINGERS.items():
            p = "hand" + x
            for i in range(3):
                n = f"{f}_0{i + 1}{x}"
                bone(n, m(pts[i]), m(pts[i + 1]), p, z=N)
                p = n
        p = "hand" + x
        tz = m(unit(HAND_N * .6 + HAND_W * -.2 + HAND_N * .2))
        for i in range(3):
            n = f"thumb_0{i + 1}{x}"
            bone(n, m(THUMB[i]), m(THUMB[i + 1]), p, z=tz)
            p = n
        bone("thigh" + x, m(HIP), m(KNEE), "pelvis")
        bone("thigh_twist_01" + x, m(HIP), m(HIP + (KNEE - HIP) * .5), "thigh" + x)
        bone("calf" + x, m(KNEE), m(ANKLE), "thigh" + x)
        bone("foot" + x, m(ANKLE), m(BALL), "calf" + x, z=UP)
        bone("ball" + x, m(BALL), m(TOE), "foot" + x, z=UP)
        # ---- controls (not exported)
        g = m(v(BALL[0], BALL[1], 0))
        bone("CTRL_foot" + x, g, g + Vector((0, -.14, 0)), "root", z=UP, deform=False)
        bone("CTRL_heel" + x, m(BALL), m(BALL) + Vector((0, .13, 0)), "CTRL_foot" + x, z=UP, deform=False)
        bone("TGT_foot" + x, m(ANKLE), m(BALL), "CTRL_heel" + x, z=UP, deform=False)
        bone("TGT_ball" + x, m(BALL), m(TOE), "CTRL_foot" + x, z=UP, deform=False)
        k = m(KNEE) + Vector((0, -.50, 0))
        bone("CTRL_knee" + x, k, k + Vector((0, -.08, 0)), "root", z=UP, deform=False)
        bone("CTRL_hand" + x, m(WRIST), m(WRIST + HAND_D * .12), "root", z=N, deform=False)
        e = m(ELBOW) + Vector((0, .45, 0))
        bone("CTRL_elbow" + x, e, e + Vector((0, .08, 0)), "root", z=UP, deform=False)
    bone("CTRL_back", (0, .30, 1.12), (0, .30, 1.36), "pelvis", deform=False)
    bone("CTRL_head", (0, .22, 1.56), (0, .22, 1.74), "spine_05", deform=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


# ---------------------------------------------------------------- weights
def skin(body, rig):
    twists = [b for b in rig.data.bones if "twist" in b.name]
    for b in twists:
        b.use_deform = False
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    for b in twists:
        b.use_deform = True
    me = body.data
    names = [g.name for g in body.vertex_groups]
    n = len(me.vertices)
    W = np.zeros((n, len(names)))
    for vt in me.vertices:
        for g in vt.groups:
            W[vt.index, g.group] = g.weight
    lone = int((W.sum(1) < 1e-4).sum())
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    ix = {k: i for i, k in enumerate(names)}

    # keep the left arm off the right half of the body, and so on
    for k, i in ix.items():
        if k.endswith("_l"):
            W[:, i] *= np.clip((co[:, 0] + .03) / .06, 0, 1)
        elif k.endswith("_r"):
            W[:, i] *= np.clip((.03 - co[:, 0]) / .06, 0, 1)

    ed = np.empty(len(me.edges) * 2, int)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    deg = np.bincount(ed.ravel(), minlength=n)[:, None]

    def smooth(W, it, mask):
        for _ in range(it):
            A = np.zeros_like(W)
            np.add.at(A, ed[:, 0], W[ed[:, 1]])
            np.add.at(A, ed[:, 1], W[ed[:, 0]])
            W = W + mask * .5 * (A / deg - W)
        return W

    # wider, softer transitions on the trunk, shoulders and hips; hands and feet stay crisp
    far = np.abs(co[:, 0])
    m = np.where((co[:, 2] > .12) & ~((far > .50)), 1.0, .25)[:, None]
    W = np.maximum(W, 0)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    W = smooth(W, 14, m)

    # the skull is rigid
    skull = np.clip((co[:, 2] - 1.575) / .05, 0, 1)
    W *= (1 - skull)[:, None]
    W[:, ix["head"]] += skull

    finish_weights(body, rig, W, names, co, lone)


def finish_weights(body, rig, W, names, co, lone=0):
    n, ix = len(co), {k: i for i, k in enumerate(names)}
    # hand twist along the forearm, shoulder twist along the upper arm, hip twist along the thigh
    extra = []
    for x in ("_l", "_r"):
        for limb, tw, rising in (("upperarm", "upperarm_twist_01", False), ("lowerarm", "lowerarm_twist_01", True),
                                 ("thigh", "thigh_twist_01", False)):
            b = rig.data.bones[limb + x]
            a, c = np.array(b.head_local), np.array(b.tail_local)
            t = np.clip(((co - a) @ (c - a)) / ((c - a) @ (c - a)), 0, 1)
            f = t if rising else 1 - t
            f = f * f * (3 - 2 * f)
            i = ix[limb + x]
            extra.append((tw + x, W[:, i] * f))
            W[:, i] *= 1 - f
    names += [e[0] for e in extra]
    W = np.column_stack([W] + [e[1] for e in extra])

    # at most 8 influences (Unreal's default), normalised
    order = np.argsort(-W, axis=1)[:, 8:]
    np.put_along_axis(W, order, 0, axis=1)
    W[W < .002] = 0
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    body.vertex_groups.clear()
    for i, k in enumerate(names):
        g = body.vertex_groups.new(name=k)
        q = np.round(W[:, i] * 500).astype(int)
        o = np.argsort(q, kind="stable")
        vals, start = np.unique(q[o], return_index=True)
        for vv, part in zip(vals, np.split(o, start[1:])):
            if vv:
                g.add(part.tolist(), vv / 500, "REPLACE")
    print("WEIGHTS unweighted by heat:", lone, "| after:", int((W.sum(1) < .5).sum()), "| groups", len(names))


# ---------------------------------------------------------------- limits, IK, controls
LIMITS = {  # degrees, local axes (min, max): X bend, Y twist, Z side
    "spine_01": ((-12, 18), (-6, 6), (-10, 10)), "spine_02": ((-14, 18), (-6, 6), (-10, 10)),
    "spine_03": ((-12, 18), (-10, 10), (-10, 10)), "spine_04": ((-12, 18), (-12, 12), (-10, 10)),
    "spine_05": ((-12, 18), (-12, 12), (-8, 8)), "neck_01": ((-25, 25), (-25, 25), (-18, 18)),
    "neck_02": ((-20, 22), (-28, 28), (-16, 16)), "head": ((-30, 28), (-32, 32), (-18, 18)),
    "lowerarm": ((-3, 150), (-85, 85), (0, 0)), "hand": ((-80, 72), (-25, 25), (-32, 32)),
    "calf": ((-152, 2), (-12, 12), (0, 0)), "foot": ((-55, 32), (-18, 18), (-25, 25)), "ball": ((-35, 75), (0, 0), (0, 0)),
}
for _f in FINGERS:
    LIMITS[_f + "_01"] = ((-92, 28), (-5, 5), (-18, 18))
    LIMITS[_f + "_02"] = ((-108, 2), (0, 0), (0, 0))
    LIMITS[_f + "_03"] = ((-80, 6), (0, 0), (0, 0))
LIMITS["clavicle_l"] = ((-25, 32), (-25, 25), (-12, 42))
LIMITS["clavicle_r"] = ((-25, 32), (-25, 25), (-42, 12))


def twist_driver(rig, target, source, factor):
    pb = rig.pose.bones[target]
    d = pb.driver_add("rotation_euler", 1).driver
    d.type = "SCRIPTED"
    vr = d.variables.new()
    vr.name = "t"
    vr.type = "TRANSFORMS"
    q = vr.targets[0]
    q.id, q.bone_target, q.transform_type, q.transform_space = rig, source, "ROT_Y", "LOCAL_SPACE"
    q.rotation_mode = "SWING_TWIST_Y"
    d.expression = f"t * {factor}"


def constrain(rig):
    pbs = rig.pose.bones
    for pb in pbs:
        pb.rotation_mode = "XYZ" if not pb.name.startswith(("upperarm_l", "upperarm_r", "thigh_l", "thigh_r", "pelvis", "CTRL_hand", "CTRL_foot")) else "QUATERNION"
    rig["arm_ik_l"] = 0.0
    rig["arm_ik_r"] = 0.0
    rig["leg_ik_l"] = 1.0
    rig["leg_ik_r"] = 1.0
    for k in ("arm_ik_l", "arm_ik_r", "leg_ik_l", "leg_ik_r"):
        rig.id_properties_ui(k).update(min=0.0, max=1.0, description="1 = follows the hand/foot control, 0 = rotate the bones directly")

    def slider(con, prop):
        d = con.driver_add("influence").driver
        d.type = "AVERAGE"
        vr = d.variables.new()
        vr.targets[0].id = rig
        vr.targets[0].data_path = f'["{prop}"]'

    # the back and head controls spread one rotation over many vertebrae
    for ctrl, bones in (("CTRL_back", (("spine_01", .16), ("spine_02", .20), ("spine_03", .22), ("spine_04", .22), ("spine_05", .20))),
                        ("CTRL_head", (("neck_01", .30), ("neck_02", .30), ("head", .40)))):
        for b, w in bones:
            c = pbs[b].constraints.new("COPY_ROTATION")
            c.name, c.target, c.subtarget, c.mix_mode, c.influence = "Spread", rig, ctrl, "ADD", w
            c.owner_space = c.target_space = "LOCAL"

    for name, lim in LIMITS.items():
        rest = {"lowerarm": ELBOW_REST, "calf": -KNEE_REST}.get(name, 0)
        lim = ((lim[0][0] - rest, lim[0][1] - rest), *lim[1:])
        for n in ([name] if name in pbs else [name + "_l", name + "_r"]):
            c = pbs[n].constraints.new("LIMIT_ROTATION")
            c.name, c.owner_space = "Anatomical limit", "LOCAL"
            for ax, (lo, hi) in zip("xyz", lim):
                setattr(c, f"use_limit_{ax}", True)
                setattr(c, f"min_{ax}", math.radians(lo))
                setattr(c, f"max_{ax}", math.radians(hi))

    for x in ("_l", "_r"):
        for bone, tgt, pole, prop, lim in (("calf", "TGT_foot", "CTRL_knee", "leg_ik", (-152 + KNEE_REST, KNEE_REST)),
                                           ("lowerarm", "CTRL_hand", "CTRL_elbow", "arm_ik", (-ELBOW_REST, 150 - ELBOW_REST))):
            pb = pbs[bone + x]
            pb.lock_ik_y = pb.lock_ik_z = True
            pb.use_ik_limit_x = True
            pb.ik_min_x, pb.ik_max_x = math.radians(lim[0]), math.radians(lim[1])
            c = pb.constraints.new("IK")
            c.name, c.target, c.subtarget, c.pole_target, c.pole_subtarget = "IK", rig, tgt + x, rig, pole + x
            c.chain_count, c.iterations, c.use_stretch = 2, 200, False
            # choose the pole angle that leaves the rest pose untouched
            best = None
            for coarse in (True, False):
                rng = range(-180, 180, 10) if coarse else np.arange(best[1] - 10, best[1] + 10.1, .25)
                for a in rng:
                    c.pole_angle = math.radians(float(a))
                    bpy.context.view_layer.update()
                    M = pbs[bone + x].matrix
                    R = rig.data.bones[bone + x].matrix_local
                    P = pbs[pb.parent.name].matrix
                    Q = rig.data.bones[pb.parent.name].matrix_local
                    err = sum((M.col[i] - R.col[i]).length + (P.col[i] - Q.col[i]).length for i in range(3))
                    if best is None or err < best[0]:
                        best = (err, float(a))
            c.pole_angle = math.radians(best[1])
            print("IK", bone + x, "pole", best[1], "rest error", round(best[0], 4))
            slider(c, prop + x)
        for b, t, prop in (("foot", "TGT_foot", "leg_ik"), ("ball", "TGT_ball", "leg_ik"), ("hand", "CTRL_hand", "arm_ik")):
            c = pbs[b + x].constraints.new("COPY_ROTATION")
            c.name, c.target, c.subtarget = "Follow control", rig, t + x
            slider(c, prop + x)
        twist_driver(rig, "upperarm_twist_01" + x, "upperarm" + x, -.75)
        twist_driver(rig, "thigh_twist_01" + x, "thigh" + x, -.75)
        twist_driver(rig, "lowerarm_twist_01" + x, "hand" + x, .60)


def organise(rig):
    """Bone collections and colours, so posing starts with only the useful controls on screen."""
    arm = rig.data
    cols = {k: arm.collections.new(k) for k in ("Controls", "Body", "Fingers", "Helpers")}
    for b in arm.bones:
        if b.name.startswith("CTRL"):
            k, pal = "Controls", "THEME09" if b.name.endswith("_l") else "THEME01" if b.name.endswith("_r") else "THEME03"
        elif b.name.startswith("TGT") or "twist" in b.name:
            k, pal = "Helpers", "DEFAULT"
        elif any(b.name.startswith(f) for f in (*FINGERS, "thumb")):
            k, pal = "Fingers", "THEME04"
        else:
            k, pal = "Body", "DEFAULT"
        cols[k].assign(b)
        b.color.palette = pal
    cols["Helpers"].is_visible = False
    cols["Fingers"].is_visible = False
    rig.show_in_front = True
    arm.display_type = "STICK"


def main():
    out = sys.argv[sys.argv.index("--") + 1]
    body = bpy.data.objects["Body"]
    body.data.materials.clear()
    body.data.materials.append(material("Skin", (.56, .34, .25), .50, .12))
    body.data.materials.append(material("Suit", (.035, .04, .05), .62))
    suit_cuts(body)
    if "Body_sculpt" in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects["Body_sculpt"])
    rig = build_armature()
    skin(body, rig)
    constrain(rig)
    organise(rig)
    body.name = "Dancer_Body"
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print("RIG OK bones", len(rig.data.bones), "deform", sum(b.use_deform for b in rig.data.bones), "verts", len(body.data.vertices))


if __name__ == "__main__":
    main()
