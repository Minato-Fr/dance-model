"""Realistic leader and follower: MPFB (MakeHuman) bodies on the dancer rig.

blender -b --python human.py -- <out.blend>

Needs the free MPFB extension. Body shapes and their hand-made skin weights come from MPFB
(CC0); the skeleton, spine controls, limits and foot/hand controls are those of rig.py.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import rig as R
from anatomy import FINGERS, unit

RACE = {"asian": .2, "caucasian": .6, "african": .2}
PEOPLE = {
    "Leader": dict(
        shape=dict(gender=1.0, age=.52, muscle=.68, weight=.46, proportions=.75, height=.55, cupsize=.5, firmness=.5, race=RACE),
        skin=(.50, .29, .20), lips=(.36, .165, .125), hair=(.030, .018, .012), iris=(.10, .055, .025),
        top=(.035, .05, .085), bottom=(.022, .022, .026), shoes=(.012, .012, .014), sleeve=.62, loose=(.007, .012), bun=False),
    "Follower": dict(
        shape=dict(gender=0.0, age=.50, muscle=.60, weight=.42, proportions=.75, height=.55, cupsize=.42, firmness=.65, race=RACE),
        skin=(.60, .37, .28), lips=(.42, .15, .13), hair=(.060, .028, .014), iris=(.05, .10, .06),
        top=(.23, .018, .045), bottom=(.020, .020, .026), shoes=(.26, .17, .11), sleeve=.30, loose=(.005, .004), bun=True),
}
CURRENT = ["Leader"]
MATS = ("Skin", "Lips", "Hair", "EyeWhite", "Iris", "Pupil", "Top", "Bottom", "Shoes")


def activate(*obs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]


def landmarks(src):
    """Joint positions of the MPFB skeleton, in the vocabulary of anatomy.py."""
    H = {b.name: np.array(b.head_local) for b in src.data.bones}
    T = {b.name: np.array(b.tail_local) for b in src.data.bones}
    L = {}
    line = np.array([H["spine_01"], H["spine_02"], H["spine_03"], T["spine_03"], H["neck_01"]])
    at = lambda f: np.array([np.interp(line[0, 2] + f * (line[-1, 2] - line[0, 2]), line[:, 2], line[:, k]) for k in range(3)])
    L["SPINE"] = {"pelvis": H["pelvis"], "spine_01": at(0), "spine_02": at(.14), "spine_03": at(.30), "spine_04": at(.49), "spine_05": at(.70),
                  "neck_01": H["neck_01"], "neck_02": (H["neck_01"] + H["head"]) / 2, "head": H["head"], "head_end": T["head"]}
    for k in L["SPINE"].values():
        k[0] = 0
    L.update(HIP=H["thigh_l"], KNEE=H["calf_l"], ANKLE=H["foot_l"], BALL=H["ball_l"], TOE=T["ball_l"], CLAV=H["clavicle_l"],
             SHOULDER=H["upperarm_l"], ELBOW=H["lowerarm_l"], WRIST=H["hand_l"])
    L["FINGERS"] = {f: [H[f"{f}_0{i}_l"] for i in (1, 2, 3)] + [T[f"{f}_03_l"]] for f in FINGERS}
    L["THUMB"] = [H[f"thumb_0{i}_l"] for i in (1, 2, 3)] + [T["thumb_03_l"]]
    palm = H["middle_01_l"] - H["hand_l"]
    D = unit(palm)
    W = H["index_01_l"] - H["pinky_01_l"]
    W = unit(W - W @ D * D)
    N = np.cross(D, W)
    if N @ (T["middle_03_l"] - H["middle_01_l"]) > 0:       # fingers rest curled towards the palm
        N = -N
    up, lo = unit(L["ELBOW"] - L["SHOULDER"]), unit(L["WRIST"] - L["ELBOW"])
    hinge = unit(np.cross(up, lo))
    th, ca = unit(L["KNEE"] - L["HIP"]), unit(L["ANKLE"] - L["KNEE"])
    L.update(HAND_D=D, HAND_W=W, HAND_N=N, PALM=.95 * float(np.linalg.norm(palm)), ARM_Z=(np.cross(hinge, up), np.cross(hinge, lo)),
             ELBOW_REST=math.degrees(math.acos(up @ lo)), KNEE_REST=math.degrees(math.acos(th @ ca)) * .8)
    return L


def piece(src, names, label, subdiv=1):
    """A separate object holding the faces whose corners all belong to the given vertex groups."""
    o = src.copy()
    o.data = src.data.copy()
    o.name = label
    bpy.context.collection.objects.link(o)
    ids = {g.index for g in o.vertex_groups if g.name in names}
    keep = {v.index for v in o.data.vertices if any(g.group in ids and g.weight > 0 for g in v.groups)}
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not all(v.index in keep for v in f.verts)], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(o.data)
    bm.free()
    if subdiv:
        activate(o)
        m = o.modifiers.new("s", "SUBSURF")
        m.levels = subdiv
        bpy.ops.object.modifier_apply(modifier="s")
    return o


def coords(o):
    a = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def inflate(o, amount, relax=0):
    """Push cloth away from the skin, after smoothing the anatomy out of it."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    edge = {v for v in bm.verts if v.is_boundary}
    for _ in range(relax):
        bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if v not in edge], factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.normal_update()
    d = [v.normal * amount(v.co) for v in bm.verts]
    for v, q in zip(bm.verts, d):
        v.co += q
    bm.to_mesh(o.data)
    bm.free()


def arm_weight(o, bm):
    """How much each vertex belongs to an arm, from its skin weights."""
    ids = {g.index for g in o.vertex_groups if g.name.startswith(("upperarm", "lowerarm", "hand"))}
    lay = bm.verts.layers.deform.active
    return lambda f: sum(w for v in f.verts for i, w in v[lay].items() if i in ids) / len(f.verts)


def cut(o, p, n, where=None):
    """Cut along a plane and throw away the side the normal points to. where(face, arm weight) limits it."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    p, n = Vector(p), Vector(n).normalized()
    arm = arm_weight(o, bm)
    ok = (lambda f: where(f, arm(f))) if where else (lambda f: True)
    fs = [f for f in bm.faces if ok(f)]
    geo = list({v for f in fs for v in f.verts}) + list({e for f in fs for e in f.edges}) + fs
    bmesh.ops.bisect_plane(bm, geom=geo, plane_co=p, plane_no=n, dist=1e-5)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if (f.calc_center_median() - p).dot(n) > 0 and ok(f)], context="FACES")
    bm.to_mesh(o.data)
    bm.free()


def neckline(o, centre, radii):
    """Open the collar with an ellipsoid, then pull the ragged edge onto a clean curve."""
    tree = BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(o.data)
    c, r = Vector(centre), Vector(radii)
    f = lambda p: Vector([(p[i] - c[i]) / r[i] for i in range(3)]).length
    before = {v for v in bm.verts if v.is_boundary}
    gone = [q for q in bm.faces if f(q.calc_center_median()) < 1 or (q.calc_center_median().z > c.z and abs(q.calc_center_median().x) < r.x)]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    rim = [v for v in bm.verts if v.is_boundary and v not in before]
    for _ in range(6):
        for v in rim:
            v.co = tree.find_nearest(c + (v.co - c) / f(v.co))[0]
        new = {v: sum((e.other_vert(v).co for e in v.link_edges if e.is_boundary), Vector()) / max(1, sum(e.is_boundary for e in v.link_edges)) for v in rim}
        for v in rim:
            v.co = v.co.lerp(new[v], .5)
    near = {e.other_vert(v) for v in rim for e in v.link_edges} - set(rim)
    for _ in range(3):
        bmesh.ops.smooth_vert(bm, verts=list(near), factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(o.data)
    bm.free()


def paint(o, mat, where=None):
    i = MATS.index(mat)
    if not o.data.materials:
        for m in next(q for q in bpy.data.objects if len(q.data.materials if q.type == "MESH" else ()) == len(MATS)).data.materials:
            o.data.materials.append(bpy.data.materials[f"{m.name.split('_')[0]}_{CURRENT[0]}"])
    for f in o.data.polygons:
        if where is None or where(f):
            f.material_index = i


def loose_piece(name, verts, faces, bone, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    o.vertex_groups.new(name=bone).add(range(len(verts)), 1, "REPLACE")
    return o, mat


def dress(src, L, P):
    waist = L["SPINE"]["spine_02"][2] + .005
    S, E = L["SHOULDER"], L["ELBOW"]
    parts = []
    body = piece(src, {"body"}, "body")
    full = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())

    # ---- garments, cut from MPFB's close-fitting cloth layer
    neck = L["SPINE"]["neck_01"]
    top = piece(src, {"helper-tights"}, "top", 2)
    cut(top, (0, 0, waist - .045), (0, 0, -1), lambda f, arm: arm < .5)
    neckline(top, (0, neck[1] - .01, neck[2] + .01), (.122, .16, .125) if P["bun"] else (.098, .14, .088))
    for s in (1, -1):
        m = lambda q: (q[0] * s, q[1], q[2])
        cut(top, m(S + (E - S) * P["sleeve"]), m(E - S), lambda f, arm: arm > .5 and f.calc_center_median().x * s > 0)
    hem = lambda c: .004 * max(0, min(1, (waist + .06 - c.z) / .06))
    inflate(top, lambda c: P["loose"][0] + hem(c) + (.004 if not P["bun"] else 0) * max(0, min(1, (S[2] - c.z) / .3)), 24 if not P["bun"] else 8)
    bottom = piece(src, {"helper-tights"}, "bottom")
    cut(bottom, (0, 0, -1), (0, 0, 1), lambda f, arm: arm > .4)                # no sleeves on the trousers
    cut(bottom, (0, 0, waist), (0, 0, 1))
    cut(bottom, (0, 0, L["ANKLE"][2] + (.012 if not P["bun"] else .045)), (0, 0, -1))
    kz = L["KNEE"][2]
    inflate(bottom, lambda c: .0025 + P["loose"][1] * max(0, min(1, (kz + .35 - c.z) / .45)), 10 if not P["bun"] else 3)
    shoes = piece(src, {"helper-tights"}, "shoes")
    cut(shoes, (0, 0, L["ANKLE"][2] + (.030 if not P["bun"] else -.012)), (0, 0, 1))
    inflate(shoes, lambda c: .0045 if c.z > .006 else .001, 3)
    for o, n in ((top, "Top"), (bottom, "Bottom"), (shoes, "Shoes")):
        paint(o, n)

    # ---- remove the skin that the cloth hides, so nothing can poke through
    trees = [BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get()) for o in (top, bottom, shoes)]
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.normal_update()
    hid = set()
    for v in bm.verts:
        for t in trees:
            hit = t.ray_cast(v.co - v.normal * .004, v.normal, .045)
            if hit[0] is not None:
                hid.add(v)
                break
    for _ in range(3):                                      # keep a margin of skin under every hem
        hid = {v for v in hid if all(e.other_vert(v) in hid for e in v.link_edges)}
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(v in hid for v in f.verts)], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(body.data)
    bm.free()
    lg = {g.index for g in body.vertex_groups if g.name == "lips"}
    lipv = {v.index for v in body.data.vertices if any(g.group in lg and g.weight > .5 for g in v.groups)}
    paint(body, "Skin")
    paint(body, "Lips", lambda f: all(i in lipv for i in f.vertices))

    # ---- eyes, lashes, brows, hair
    extra = []
    for s, x in ((1, "l"), (-1, "r")):
        eye = piece(src, {f"helper-{x}-eye"}, "eye" + x, 2)
        c = coords(eye)
        mid = (c.min(0) + c.max(0)) / 2
        rad = (c.max(0) - c.min(0)).max() / 2
        bmv = eye.data
        for f in bmv.polygons:
            q = np.array(f.center) - mid
            ang = math.degrees(math.acos(np.clip(-q[1] / np.linalg.norm(q), -1, 1)))
            f.material_index = MATS.index("Pupil" if ang < 11 else "Iris" if ang < 27 else "EyeWhite")
        extra.append(eye)
        lash = piece(src, {f"helper-{x}-eyelashes-2"}, "lash" + x)
        paint(lash, "Hair")
        extra.append(lash)
        vs, fs = [], []                                      # eyebrow: a tapered ribbon laid on the skin
        for i in range(17):
            t = i / 16
            bx = mid[0] + s * rad * (-.95 + 2.35 * t)
            bz = mid[2] + rad * (1.18 + .42 * math.sin(math.pi * min(1, t * .80)) - .32 * t * t)
            w = rad * (.19 if not P["bun"] else .13) * min(1, 4 * t + .25) * (1 - .80 * t**2.5)
            for k in (-1, 0, 1):
                hit = full.ray_cast(Vector((bx, mid[1] - .2, bz + k * w)), Vector((0, 1, 0)))
                vs.append(hit[0] + hit[1] * (.0011 if k == 0 else .0002))
        for i in range(16):
            for k in (0, 1):
                a = i * 3 + k
                fs.append((a, a + 3, a + 4, a + 1) if s > 0 else (a, a + 1, a + 4, a + 3))
        extra.append(loose_piece("brow" + x, vs, fs, "head", "Hair")[0])
        paint(extra[-1], "Hair")
    hair = piece(src, {"scalp"}, "hair")
    hz = coords(hair)
    lo_z, hi_z = hz[:, 2].min(), hz[:, 2].max()
    bmh = bmesh.new()
    bmh.from_mesh(hair.data)
    ring = {v for v in bmh.verts if v.is_boundary}
    for _ in range(14):                                     # an even hairline
        new = {}
        for v in ring:
            nb = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
            new[v] = v.co.lerp(sum(nb, Vector()) / len(nb), .5)
        for v, q in new.items():
            v.co = full.find_nearest(q)[0]
    for _ in range(4):
        bmesh.ops.smooth_vert(bmh, verts=list({e.other_vert(v) for v in ring for e in v.link_edges} - ring), factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    dist = {v: 0 for v in ring}
    front = list(ring)
    while front:
        nxt = []
        for v in front:
            for e in v.link_edges:
                w = e.other_vert(v)
                if w not in dist:
                    dist[w] = dist[v] + 1
                    nxt.append(w)
        front = nxt
    bmh.normal_update()
    thick = .008 if not P["bun"] else .007
    for v, d in [(v, v.normal * (.0012 + thick * min(1, dist.get(v, 9) / 5) ** .7)) for v in bmh.verts]:
        v.co += d
    bmh.to_mesh(hair.data)
    bmh.free()
    paint(hair, "Hair")
    extra.append(hair)
    if P["bun"]:
        back = hz[np.argmax(hz[:, 1])]
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=1)
        for v in bm.verts:
            v.co = Vector((v.co.x * .036, v.co.y * .030, v.co.z * .034)) + Vector((0, back[1] + .020, back[2] + .030))
        me = bpy.data.meshes.new("bun")
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new("bun", me)
        bpy.context.collection.objects.link(o)
        o.vertex_groups.new(name="head").add(range(len(me.vertices)), 1, "REPLACE")
        paint(o, "Hair")
        extra.append(o)
    return body, [top, bottom, shoes, *extra]


def weights(body, rig, L, bones):
    """MPFB weights, with its three spine bones spread over our five and its neck over two."""
    names = [g.name for g in body.vertex_groups]
    n = len(body.data.vertices)
    A = np.zeros((n, len(names)))
    for v in body.data.vertices:
        for g in v.groups:
            A[v.index, g.group] = g.weight
    col = lambda k: A[:, names.index(k)] if k in names else np.zeros(n)
    co = coords(body)
    z = co[:, 2]

    def spread(total, chain, half):
        zs = [L["SPINE"][c][2] for c in chain]
        st = []
        for q in zs[1:]:
            t = np.clip((z - q + half) / (2 * half), 0, 1)
            st.append(t * t * (3 - 2 * t))
        st = [np.ones(n)] + st + [np.zeros(n)]
        return {c: total * np.clip(st[i] - st[i + 1], 0, None) for i, c in enumerate(chain)}

    out = spread(sum(col(f"spine_0{i}") for i in (1, 2, 3)), ["spine_01", "spine_02", "spine_03", "spine_04", "spine_05"], .042)
    out.update(spread(col("neck_01"), ["neck_01", "neck_02"], .030))
    for b in bones:
        if b not in out and not b.startswith(("spine", "neck", "Root")):
            out[b] = col(b)
    keys = list(out)
    W = np.column_stack([out[k] for k in keys])
    lone = np.where(W.sum(1) < 1e-4)[0]
    good = np.where(W.sum(1) >= 1e-4)[0]
    if len(lone):
        kd = KDTree(len(good))
        for i in good:
            kd.insert(co[i], int(i))
        kd.balance()
        for i in lone:
            W[i] = W[kd.find(co[i])[1]]
    W /= W.sum(1, keepdims=True)
    R.finish_weights(body, rig, W, keys, co, len(lone))


def build(who, P):
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService
    CURRENT[0] = who
    src = HumanService.create_human(macro_detail_dict=P["shape"])
    skel = HumanService.add_builtin_rig(src, "game_engine")
    L = landmarks(skel)
    bones = [b.name for b in skel.data.bones]
    TargetService.bake_targets(src)
    src.parent = None
    for m in list(src.modifiers):
        src.modifiers.remove(m)
    src.data.materials.clear()
    for k in MATS:
        rgb = {"EyeWhite": (.78, .76, .73), "Iris": P["iris"], "Pupil": (.004, .004, .004)}.get(k) or P[k.lower()]
        rough = {"Skin": .48, "Lips": .38, "Hair": .75, "EyeWhite": .18, "Iris": .12, "Pupil": .08, "Shoes": .35}.get(k, .8)
        src.data.materials.append(R.material(f"{k}_{who}", rgb, rough, {"Skin": .06}.get(k, 0)))
    body, parts = dress(src, L, P)
    for o in parts:
        if not o.data.materials:
            for m in src.data.materials:
                o.data.materials.append(m)
    activate(body, *parts)
    bpy.ops.object.join()
    bpy.data.objects.remove(src)
    bpy.data.objects.remove(skel)
    for f in body.data.polygons:
        f.use_smooth = True
    R.__dict__.update({k: L[k] for k in L})
    rig = R.build_armature()
    weights(body, rig, L, bones)
    body.parent = rig
    body.modifiers.new("Armature", "ARMATURE").object = rig
    R.constrain(rig)
    R.organise(rig)
    rig.name, body.name = who + "_Rig", who + "_Body"
    h = coords(body)[:, 2]
    print("HUMAN", who, "height", round(float(h.max() - h.min()), 3), "m | verts", len(h), "| deform bones", sum(b.use_deform for b in rig.data.bones),
          "| elbow rest", round(L["ELBOW_REST"], 1), "knee rest", round(L["KNEE_REST"], 1), "| palm", round(L["PALM"], 3))
    return rig


def main():
    out = sys.argv[sys.argv.index("--") + 1]
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for i, (who, P) in enumerate(PEOPLE.items()):
        build(who, P)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=out)


if __name__ == "__main__":
    main()
