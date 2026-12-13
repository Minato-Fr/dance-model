"""Sugar push (West Coast Swing basic, 6 counts) for two dancers.

blender -b <rig.blend> --python sugar_push.py -- <out.blend>

Timing: 30 fps, 24 frames per beat. u = position along the slot in metres; the leader
faces +u, the follower faces -u. Count n lands on frame 1 + 24 * (n - 0.5).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

FPS, BEAT, COUNTS, LOOPS = 30, 24, 6, 2
AND = .53                       # the "&" of a triple sits slightly late: swing feel
R = math.radians


def curve(keys):
    """Smooth looping curve through {count: value}. Count runs 0.5 .. 6.5."""
    c = np.array(sorted(keys), float)
    val = np.array([keys[k] for k in sorted(keys)], float)
    cc = np.concatenate([c - 12, c - 6, c, c + 6, c + 12])
    vv = np.concatenate([val] * 5)
    m = np.zeros_like(vv)
    d = np.diff(vv) / np.diff(cc)
    h = np.diff(cc)
    for i in range(1, len(vv) - 1):     # monotone tangents: no overshoot
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def f(x):
        x = (x - .5) % 6 + .5
        i = int(np.clip(np.searchsorted(cc, x) - 1, 0, len(cc) - 2))
        s = (x - cc[i]) / h[i]
        return float((2 * s**3 - 3 * s**2 + 1) * vv[i] + (s**3 - 2 * s**2 + s) * h[i] * m[i]
                     + (-2 * s**3 + 3 * s**2) * vv[i + 1] + (s**3 - s**2) * h[i] * m[i + 1])
    return f


def ease(s):
    s = min(max(s, 0), 1)
    return s * s * s * (s * (6 * s - 15) + 10)


A3, A5 = 3 + AND, 5 + AND

LEADER = dict(
    name="Leader", sign=1, yaw=90,
    # (count it lands, foot, ball position along the slot)
    steps=[(1, "l", .24), (2, "r", .14), (3, "l", -.16), (A3, "r", .10), (4, "l", .28), (5, "r", .46), (A5, "l", .50), (6, "r", .54)],
    u={1: .25, 2: .07, 3: -.04, 3.4: -.06, 4: .12, 5: .33, A5: .38, 6: .41},
    drop={1: .022, 2: .028, 3: .048, 3.4: .062, 4: .032, 5: .024, 6: .030},
    pitch={1: 1, 2: 1, 3: 0, 3.4: -2, 4: 2, 5: 0, 6: -3},                          # whole pelvis, + = forward
    back={1: 3, 2: 7, 3: 17, 3.4: 21, 4: 8, 5: 0, 6: -4},                          # + = round, - = open
    twist={1: -12, 2: -2, 3: 0, 4: 0, 5: -10, 6: -14},                             # + = turns to its left
    look=7,
    clav_main={1: 14, 2: 6, 3: 4, 3.4: 6, 4: 6, 5: 14, 6: 18}, clav_free={1: 0, 2: 10, 3: 5, 3.4: 6, 4: 6, 5: 0, 6: 0},
    free={.7: (.28, .15, 1.00), 1.2: (.27, .26, 1.04), 5: (.27, .24, 1.04), 6: (.28, .12, .99)},
)
FOLLOWER = dict(
    name="Follower", sign=-1, yaw=-90,
    steps=[(1, "r", 1.08), (2, "l", .68), (3, "r", .38), (A3, "l", .66), (4, "r", .97), (5, "l", 1.29), (A5, "r", 1.37), (6, "l", 1.40)],
    u={1: 1.33, 2: .88, 3: .57, 3.4: .55, 4: .86, 5: 1.30, A5: 1.41, 6: 1.49},
    drop={1: .026, 2: .026, 3: .040, 3.4: .050, 4: .030, 5: .026, 6: .044},
    pitch={1: 1, 2: 2, 3: 3, 3.4: 4, 4: 1, 5: -3, 6: -6},
    back={1: -2, 2: -4, 3: 0, 3.4: 3, 4: -4, 5: -8, 6: -12},
    twist={1: 10, 2: 2, 3: 0, 4: 0, 5: 14, 6: 20},
    look=2,
    clav_main={1: 14, 2: 6, 3: 2, 3.4: 4, 4: 6, 5: 14, 6: 20}, clav_free={1: 0, 2: 10, 3: 4, 3.4: 5, 4: 6, 5: -6, 6: -10},
    free={.7: (.39, -.01, 1.05), 1.2: (.40, .20, 1.04), 5: (.38, .10, 1.02), 6: (.39, -.03, 1.05)},
)

# where the joined hands are: (slot, across the slot, height)
HAND_U = curve({1: .82, 2: .48, 3: .265, 3.4: .245, 4: .49, 5: .84, 6: .965})
HAND_Z = curve({1: 1.10, 2: 1.08, 3: 1.08, 3.4: 1.06, 4: 1.08, 5: 1.10, 6: 1.10})
HAND_Y = curve({1: .07, 2: .13, 3: .17, 3.4: .18, 4: .13, 5: .07, 6: .05})
BOTH = curve({1.2: 0, 1.95: 1, 4.1: 1, 4.75: 0})          # second pair of hands: caught on 2, released after 4


def foot_state(steps, foot, x):
    """ball position, height, extra heel lift for a foot at count x (0.5..6.5)"""
    mine = [s for s in steps if s[1] == foot]
    ext = [(c + k * 6, u) for k in (-1, 0, 1) for c, _, u in mine]
    order = sorted(c + k * 6 for k in (-1, 0, 1) for c, _, _ in steps)
    ext.sort()
    for (c0, u0), (c1, u1) in zip(ext, ext[1:]):
        if c0 <= x < c1:
            prev = max(c for c in order if c < c1 - 1e-6)
            dur = min(.72, (c1 - prev) * .95)
            s = (x - (c1 - dur)) / dur
            far = abs(u1 - u0)
            since = x - c0
            settle = 16 * (1 - ease(since / .22)) if since < .22 else 0           # lands on the ball, then the heel melts down
            if s <= 0:
                pre = ease(1 + s * dur / .22) if s * dur > -.22 else 0
                return u0, 0.0, max(settle, 26 * pre)
            return u0 + (u1 - u0) * ease(s), (.022 + .06 * min(far, .5)) * math.sin(math.pi * s) ** 1.2, 26 * (1 - s) ** 1.5 + 16 * s
    raise ValueError(x)


def set_arm_space(pb, M):
    pb.matrix_basis = pb.bone.matrix_local.inverted() @ M


def frame_axes(y, z):
    y = Vector(y).normalized()
    z = Vector(z)
    z = (z - y * z.dot(y)).normalized()
    x = y.cross(z)
    return Matrix((x, y, z)).transposed()


def animate(rig, D):
    P = rig.pose.bones
    sg = D["sign"]
    to_local = Matrix.Rotation(R(-D["yaw"]), 4, "Z")      # slot space -> the dancer's own space (it faces -Y)
    C = {k: curve(D[k]) for k in ("u", "drop", "pitch", "back", "twist", "clav_main", "clav_free")}
    free = [curve({k: val[i] for k, val in D["free"].items()}) for i in range(3)]
    main, other = ("l", "r") if sg == 1 else ("r", "l")
    side = {"l": 1, "r": -1}
    for k in ("arm_ik_l", "arm_ik_r", "leg_ik_l", "leg_ik_r"):
        rig[k] = 1.0
    rest_pelvis = P["pelvis"].bone.matrix_local
    # body proportions: the same choreography fits any height
    stand = P["pelvis"].bone.head_local.z
    tall = stand / .955
    legs = P["thigh_l"].bone.length + P["calf_l"].bone.length
    arm = min(1, (P["upperarm_l"].bone.length + P["lowerarm_l"].bone.length) / .530)
    grasp = P["hand_l"].bone.length / .090 * .105
    last = {}
    keyed = set()

    def key(name, f, loc=False):
        pb = P[name]
        if pb.rotation_mode == "QUATERNION":
            q = pb.rotation_quaternion.copy()
            if name in last and last[name].dot(q) < 0:
                pb.rotation_quaternion = -q
            last[name] = pb.rotation_quaternion.copy()
            pb.keyframe_insert("rotation_quaternion", frame=f, group=name)
        else:
            pb.keyframe_insert("rotation_euler", frame=f, group=name)
        if loc:
            pb.keyframe_insert("location", frame=f, group=name)
        keyed.add(name)

    def support(x):
        """-1..1, which foot carries the weight (+1 = left)"""
        ev = sorted((c + k * 6, side[ft]) for k in (-1, 0, 1) for c, ft, _ in D["steps"])
        i = max(j for j, e in enumerate(ev) if e[0] <= x)
        (c0, s0), (c1, s1) = ev[i], ev[i + 1]
        return s0 + (s1 - s0) * ease((x - c0) / (c1 - c0))

    total = BEAT * COUNTS * LOOPS
    heels = {"l": [], "r": []}
    for f in range(1, total + 2):
        x = ((f - 1) / BEAT) % COUNTS + .5
        sup = support(x)
        # ---- pelvis
        pitch, back, twist = C["pitch"](x), C["back"](x), C["twist"](x)
        u = C["u"](x)
        z = stand - C["drop"](x) - .010 * math.cos(2 * math.pi * x)
        yaw = -5 * sup + twist * .25
        rot = Euler((0, 0, 0)).to_matrix()
        rot = Matrix.Rotation(R(yaw), 3, "Z") @ Matrix.Rotation(R(pitch), 3, "X") @ Matrix.Rotation(R(3.5 * sup), 3, "Y")
        loc = to_local @ Vector((u, 0, z))
        loc.x += .028 * sup
        M = Matrix.Translation(loc) @ rot.to_4x4() @ rest_pelvis.to_3x3().to_4x4()
        set_arm_space(P["pelvis"], M)
        key("pelvis", f, True)
        # ---- back and head: the gaze stays on the partner whatever the back does
        P["CTRL_back"].rotation_euler = (R(back), R(twist * .75 + 5 * sup), R(-2.5 * sup))
        P["CTRL_head"].rotation_euler = (R(np.clip(D["look"] - (pitch + back) * .85, -42, 42)), R(-(yaw + twist * .75 + 5 * sup) * .85), R(0))
        key("CTRL_back", f)
        key("CTRL_head", f)
        # ---- feet
        for s in "lr":
            bu, h, heel = foot_state(D["steps"], s, x)
            g = to_local @ Vector((bu, 0, h))
            g.x = side[s] * .088
            turn = Matrix.Rotation(R(side[s] * 9), 4, "Z")
            rest = P["CTRL_foot_" + s].bone.matrix_local
            set_arm_space(P["CTRL_foot_" + s], Matrix.Translation(g) @ turn @ rest.to_3x3().to_4x4())
            # raise the heel when the leg would otherwise be too short
            hip = M @ rest_pelvis.inverted() @ P["thigh_" + s].bone.head_local
            ball0, ank0 = P["ball_" + s].bone.head_local, P["foot_" + s].bone.head_local
            off = ank0 - ball0
            reach = .9625 * legs                                  # never fully straight: avoids knee snap
            a = heel
            while a < 62:
                o = turn.to_3x3() @ (Matrix.Rotation(R(a), 3, "X") @ off)
                ank = g + Vector((0, 0, ball0.z)) + o
                if (ank - hip).length <= reach:
                    break
                a += .1
            heels[s].append(a)
            key("CTRL_foot_" + s, f, True)
            kp = g + turn.to_3x3() @ Vector((side[s] * .03, -.45, 0))
            kp.z = .52 * tall
            krest = P["CTRL_knee_" + s].bone.matrix_local
            set_arm_space(P["CTRL_knee_" + s], Matrix.Translation(kp) @ krest.to_3x3().to_4x4())
            key("CTRL_knee_" + s, f, True)
        # ---- hands
        hu, hy, hz = HAND_U(x), HAND_Y(x), HAND_Z(x)
        both = BOTH(x)
        for s in (main, other):
            isf = s == other
            across = -hy if isf else hy                                   # leader's left / follower's right: same side of the slot
            wrist = Vector((hu - sg * grasp * .76, across, hz - .035 * sg))
            wrist = to_local @ wrist
            fw = to_local.to_3x3() @ Vector((sg, 0, 0))
            med = Vector((-side[s], 0, 0))
            up = Vector((0, 0, 1))
            if sg == 1:     # leader offers the hand: palm up and inwards
                hand_rot = frame_axes(fw + up * .10 + med * .10, -up * .85 - med * .55)
            else:           # follower hooks over it: palm down
                hand_rot = frame_axes(fw - up * .18 + med * .10, up * .95 - med * .25)
            grip = 1.0
            if isf:
                fx, fy, fz = (c(x) for c in free)
                rel = Vector((side[s] * fx * arm, loc.y - fy * arm, fz * tall - (stand - z)))
                rel.x += loc.x
                relaxed = frame_axes(Vector((side[s] * .55, -.45, -.62 if sg == 1 else -.25)), Vector((side[s] * .75, -.1, .6)))
                wrist = rel.lerp(wrist, both)
                hand_rot = relaxed.to_quaternion().slerp(hand_rot.to_quaternion(), both).to_matrix()
                grip = both
            hold = .55 if sg == 1 else .80                            # the leader's fingers stay open under the follower's
            set_arm_space(P["CTRL_hand_" + s], Matrix.Translation(wrist) @ hand_rot.to_4x4())
            key("CTRL_hand_" + s, f, True)
            el = Vector((loc.x + side[s] * .42, loc.y + .32, .88 * tall))
            erest = P["CTRL_elbow_" + s].bone.matrix_local
            set_arm_space(P["CTRL_elbow_" + s], Matrix.Translation(el) @ erest.to_3x3().to_4x4())
            key("CTRL_elbow_" + s, f, True)
            pro = C["clav_free" if isf else "clav_main"](x)
            P["clavicle_" + s].rotation_euler = (R(pro), 0, R(-2 * side[s]))
            key("clavicle_" + s, f)
            # hooked fingers: middle and ring carry the connection, as taught in the lesson
            for i, (fn, amt) in enumerate((("index", .75), ("middle", 1.0), ("ring", 1.0), ("pinky", .85))):
                a = 10 + 5 * i
                for j, (rel_a, hook) in enumerate(((a, 18), (a + 8, 52), (a, 30)), 1):
                    P[f"{fn}_0{j}_{s}"].rotation_euler = (R(-(rel_a * (1 - grip) + hook * amt * grip * hold)), 0, 0)
                    if f % 4 == 1:
                        key(f"{fn}_0{j}_{s}", f)
    # heels roll up and down over several frames, which keeps the knees fluid
    n = BEAT * COUNTS
    kern = np.exp(-.5 * (np.arange(-8, 9) / 2.2) ** 2)
    kern /= kern.sum()
    for s in "lr":
        one = np.array(heels[s][:n])
        soft = sum(w * np.roll(one, k) for w, k in zip(kern, range(-8, 9)))
        for f in range(1, total + 2):
            P["CTRL_heel_" + s].rotation_euler = (R(soft[(f - 1) % n]), 0, 0)
            key("CTRL_heel_" + s, f)
    act = rig.animation_data.action
    act.name = f"SugarPush_{D['name']}"
    act.use_fake_user = True
    print("ANIM", act.name, "controls", len(keyed), "frames", total)


def duplicate(rig, body):
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.duplicate(linked=False)
    sel = bpy.context.selected_objects
    r2 = next(o for o in sel if o.type == "ARMATURE")
    b2 = next(o for o in sel if o.type == "MESH")
    for pb in r2.pose.bones:
        for c in pb.constraints:
            for a in ("target", "pole_target"):
                if getattr(c, a, None) == rig:
                    setattr(c, a, r2)
    for d in r2.animation_data.drivers:
        for vr in d.driver.variables:
            for t in vr.targets:
                if t.id == rig:
                    t.id = r2
    for m in b2.modifiers:
        if m.type == "ARMATURE":
            m.object = r2
    return r2, b2


def stage():
    S = bpy.context.scene
    S.render.fps, S.frame_start, S.frame_end = FPS, 1, BEAT * COUNTS * LOOPS
    bpy.ops.mesh.primitive_plane_add(size=24)
    fl = bpy.context.object
    fl.name = "Floor"
    m = bpy.data.materials.new("Floor")
    if m.node_tree is None:
        m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (.16, .165, .18, 1)
    b.inputs["Roughness"].default_value = .42
    fl.data.materials.append(m)
    w = bpy.data.worlds.new("Studio")
    S.world = w
    if w.node_tree is None:
        w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.30, .33, .38, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = .55
    for n, loc, e, size, col in (("Key", (-1.6, -3.6, 3.6), 260, 2.2, (1, .95, .88)), ("Fill", (4, -2.4, 2.2), 90, 2.5, (.80, .88, 1)),
                                 ("Rim", (1.0, 3.2, 3.4), 220, 1.8, (1, 1, 1))):
        l = bpy.data.lights.new(n, "AREA")
        l.energy, l.size, l.color = e, size, col
        o = bpy.data.objects.new(n, l)
        o.location = loc
        o.rotation_euler = (Vector((.6, 0, .9)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        S.collection.objects.link(o)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.lens = 50
    cam.location = (.15, -5.3, 1.35)
    cam.rotation_euler = (Vector((.62, 0, .90)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    S.collection.objects.link(cam)
    S.camera = cam
    S.render.engine = "BLENDER_EEVEE"
    S.eevee.taa_render_samples = 24
    S.render.resolution_x, S.render.resolution_y = 1280, 720
    S.view_settings.view_transform = "AgX"


def check(rigs):
    """Numbers that matter: do the hands meet, do the planted feet stay put, does anything sink."""
    S = bpy.context.scene
    L, F = rigs
    hand, reach, low, slide, gap, prev = [], [], [], [], [], {}
    for f in range(1, BEAT * COUNTS + 1):
        S.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        e = [r.evaluated_get(dg) for r in rigs]
        tip = lambda r, b: r.matrix_world @ r.pose.bones[b].tail
        mid = lambda r: r.matrix_world @ ((r.pose.bones['head'].head + r.pose.bones['head'].tail) / 2)
        gap.append((mid(e[0]) - mid(e[1])).length)
        hand.append((tip(e[0], "hand_l") - tip(e[1], "hand_r")).length)
        for r in e:
            for s in "lr":
                reach.append((r.pose.bones["hand_" + s].head - r.pose.bones["CTRL_hand_" + s].head).length)
                b = r.pose.bones["ball_" + s].head.copy()
                t = r.pose.bones["TGT_ball_" + s].head
                low.append((b - t).length)
                k = (r.name, s)
                g = r.pose.bones["CTRL_foot_" + s].head
                if k in prev and g.z < 1e-4 and prev[k][1] < 1e-4:
                    slide.append((b - prev[k][0]).length)
                prev[k] = (b, g.z)
    mm = lambda a: f"max {max(a) * 1000:.1f} mm, mean {sum(a) / len(a) * 1000:.1f} mm"
    print("CHECK head centres, closest:", round(min(gap) * 100, 1), "cm (they touch under about 20)")
    print("CHECK joined palms apart:", mm(hand))
    print("CHECK hand misses its target:", mm(reach), "worst frame", reach.index(max(reach)) // 4 + 1, "slot", reach.index(max(reach)) % 4)
    print("CHECK foot misses its target:", mm(low), "worst frame", low.index(max(low)) // 4 + 1, "slot", low.index(max(low)) % 4)
    print("CHECK planted foot slides per frame:", mm(slide))


def one_body_twice():
    rig, body = bpy.data.objects["Dancer_Rig"], bpy.data.objects["Dancer_Body"]
    r2, b2 = duplicate(rig, body)
    rig.name, body.name, r2.name, b2.name = "Leader_Rig", "Leader_Body", "Follower_Rig", "Follower_Body"
    suit = b2.data.materials[1].copy()
    suit.name = "Suit_Follower"
    suit.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.20, .018, .045, 1)
    b2.data.materials[1] = suit
    return rig, r2


def main():
    out = sys.argv[sys.argv.index("--") + 1]
    bpy.context.scene.render.fps = FPS
    if "Follower_Rig" in bpy.data.objects:           # two different bodies, from human.py
        rig, r2 = bpy.data.objects["Leader_Rig"], bpy.data.objects["Follower_Rig"]
    else:
        rig, r2 = one_body_twice()
    for r, D in ((rig, LEADER), (r2, FOLLOWER)):
        r.rotation_euler = (0, 0, R(D["yaw"]))
        animate(r, D)
    stage()
    check((rig, r2))
    bpy.context.scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=out)


if __name__ == "__main__":
    main()
