"""Sculpt the body: anatomical volumes fused into one skin, then reduced adaptively.

blender -b --factory-startup --python body.py -- <out.blend> [voxel_mm] [faces]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
import openvdb

from anatomy import *

F = np.float32


class Field:
    """Signed distance field over the x >= 0 half of the body."""

    def __init__(self, h, lo, hi):
        self.h = h
        self.lo = np.array([0.0, lo[1], lo[2]])
        n = np.ceil((np.array(hi) - self.lo) / h).astype(int)
        self.ax = [(self.lo[i] + (np.arange(n[i]) + 0.5) * h).astype(F) for i in range(3)]
        self.d = np.full(n, 0.06, dtype=F)

    def _box(self, lo, hi, pad):
        s = []
        for i in range(3):
            a = np.searchsorted(self.ax[i], lo[i] - pad)
            b = np.searchsorted(self.ax[i], hi[i] + pad)
            s.append(slice(a, b))
        return tuple(s)

    def _pts(self, s):
        return np.meshgrid(*(self.ax[i][s[i]] for i in range(3)), indexing="ij", sparse=True)

    def blend(self, s, b, k, mode):
        a = self.d[s]
        win = 1.0
        for i in range(3):
            c = self.ax[i][s[i]]
            if not len(c):
                return
            e = np.full(len(c), 1.0, dtype=F)
            if s[i].start > 0:
                e = np.minimum(e, (c - c[0]) / 0.02)
            if s[i].stop < len(self.ax[i]):
                e = np.minimum(e, (c[-1] - c) / 0.02)
            win = win * e.reshape([-1 if j == i else 1 for j in range(3)])
        if mode == "sub":
            b, a = -b, a
            h = win * np.maximum(k - np.abs(a - b), 0) / k
            self.d[s] = np.maximum(a, b) + h * h * k * 0.25
        else:
            h = win * np.maximum(k - np.abs(a - b), 0) / k
            self.d[s] = np.minimum(a, b) - h * h * k * 0.25

    # primitives -------------------------------------------------------
    def cone(self, p0, p1, r0, r1, k=0.01, mode="add"):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        r = max(r0, r1)
        s = self._box(np.minimum(p0, p1) - r, np.maximum(p0, p1) + r, k + 0.035)
        X, Y, Z = self._pts(s)
        ab = p1 - p0
        L2 = max(float(ab @ ab), 1e-12)
        t = np.clip(((X - p0[0]) * ab[0] + (Y - p0[1]) * ab[1] + (Z - p0[2]) * ab[2]) / L2, 0, 1)
        d = np.sqrt((X - p0[0] - t * ab[0]) ** 2 + (Y - p0[1] - t * ab[1]) ** 2 + (Z - p0[2] - t * ab[2]) ** 2)
        self.blend(s, (d - (r0 + (r1 - r0) * t)).astype(F), k, mode)

    def ell(self, c, r, axis=(0, 0, 1), normal=(0, -1, 0), k=0.02, mode="add"):
        """Ellipsoid; r = (across, along normal, along axis)."""
        c = np.asarray(c, float)
        a = unit(axis)
        n = np.asarray(normal, float)
        n = unit(n - (n @ a) * a)
        w = np.cross(a, n)
        R = max(r)
        s = self._box(c - R, c + R, k + 0.035)
        X, Y, Z = self._pts(s)
        X, Y, Z = X - c[0], Y - c[1], Z - c[2]
        q = [X * e[0] + Y * e[1] + Z * e[2] for e in (w, n, a)]
        k0 = np.sqrt(sum((qi / ri) ** 2 for qi, ri in zip(q, r)))
        k1 = np.sqrt(sum((qi / ri ** 2) ** 2 for qi, ri in zip(q, r)))
        d = k0 * (k0 - 1) / np.maximum(k1, 1e-6)
        d = np.where(k0 < 1e-3, -min(r), d)
        self.blend(s, d.astype(F), k, mode)

    def loft(self, p0, p1, front, table, k=0.02, n=2.0):
        """Sections along p0->p1. table rows: t, outer(+side), inner(-side), front, back[, forward offset]."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        a = (p1 - p0) / L
        f = np.asarray(front, float)
        f = unit(f - (f @ a) * a)
        sd = np.cross(a, f)
        if sd[0] < 0:
            sd = -sd
        T = np.array(table, float)
        tt = np.linspace(T[0, 0], T[-1, 0], 400)
        prof = [smooth_interp(tt, T[:, 0], T[:, i]) for i in range(1, 5)]
        R = T[:, 1:5].max() + (np.abs(T[:, 5]).max() if T.shape[1] > 5 else 0)
        e0, e1 = p0 + a * L * T[0, 0], p0 + a * L * T[-1, 0]
        s = self._box(np.minimum(e0, e1) - R, np.maximum(e0, e1) + R, k + 0.035)
        X, Y, Z = self._pts(s)
        X, Y, Z = X - p0[0], Y - p0[1], Z - p0[2]
        h = X * a[0] + Y * a[1] + Z * a[2]
        u = X * sd[0] + Y * sd[1] + Z * sd[2]
        w = X * f[0] + Y * f[1] + Z * f[2]
        t = h / L
        tc = np.clip(t, T[0, 0], T[-1, 0])
        g = lambda i: np.interp(tc, tt, prof[i]).astype(F)
        if T.shape[1] > 5:
            prof.append(smooth_interp(tt, T[:, 0], T[:, 5]))
            w = w - g(4)
        ru = np.where(u > 0, g(0), g(1))
        rw = np.where(w > 0, g(2), g(3))
        r = np.sqrt(u * u + w * w)
        rho = (np.abs(u / ru) ** n + np.abs(w / rw) ** n) ** (1.0 / n)
        rad = np.where(rho > 1e-3, r - r / np.maximum(rho, 1e-3), -np.minimum(ru, rw))
        over = np.abs(t - tc) * L
        d = np.where(over > 0, np.sqrt(np.maximum(rad, 0) ** 2 + over ** 2), rad)
        self.blend(s, d.astype(F), k, "add")


def smooth_interp(x, xp, fp):
    """Monotone-ish cubic Hermite interpolation."""
    m = np.gradient(fp, xp)
    i = np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    h = xp[i + 1] - xp[i]
    s = (x - xp[i]) / h
    return ((2 * s**3 - 3 * s**2 + 1) * fp[i] + (s**3 - 2 * s**2 + s) * h * m[i]
            + (-2 * s**3 + 3 * s**2) * fp[i + 1] + (s**3 - s**2) * h * m[i + 1])


FWD = v(0, -1, 0)


def sculpt(h):
    B = Field(h, (0, -0.24, -0.01), (0.72, 0.17, 1.78))

    # ---- torso: half-width, front depth, back depth measured at each height
    z0, z1 = 0.815, 1.49
    rows = [  # z, half width, front, back
        (0.815, .040, .025, .030), (0.830, .085, .050, .060), (0.860, .128, .078, .084), (0.900, .156, .092, .096),
        (0.940, .164, .096, .100), (0.980, .160, .097, .096), (1.020, .149, .096, .084),
        (1.060, .137, .092, .074), (1.100, .131, .089, .070), (1.140, .131, .089, .073),
        (1.180, .136, .093, .081), (1.220, .142, .099, .091), (1.260, .147, .103, .100),
        (1.300, .149, .102, .106), (1.340, .147, .095, .109), (1.380, .138, .083, .108),
        (1.420, .112, .064, .100), (1.450, .080, .044, .090), (1.490, .052, .026, .078)]
    T = [((z - z0) / (z1 - z0), w, w, f, b) for z, w, f, b in rows]
    B.loft(v(0, 0, z0), v(0, 0, z1), FWD, T, k=0.01, n=2.25)

    # ---- back and shoulder girdle
    B.ell((.106, .044, 1.270), (.042, .046, .125), axis=(.22, 0, 1), k=.045)            # latissimus
    B.ell((.084, .084, 1.350), (.052, .022, .078), axis=(-.20, -.12, 1), normal=(.25, 1, 0), k=.050)  # scapula
    B.ell((.132, .052, 1.375), (.048, .036, .055), axis=(.5, 0, 1), normal=(0, 1, 0), k=.045)         # infraspinatus / teres
    B.ell((.034, .062, 1.100), (.028, .028, .130), axis=(0, .06, 1), normal=(0, 1, 0), k=.045)        # erector spinae
    B.cone((.026, .044, 1.550), (.145, .030, 1.440), .026, .023, k=.045)                 # upper trapezius
    B.ell((.078, .028, 1.440), (.066, .040, .028), axis=(0, 0, 1), k=.045)               # fills the supraclavicular space
    B.ell((.050, .066, 1.430), (.062, .034, .070), axis=(.5, 0, 1), normal=(0, 1, 0), k=.045)
    B.cone((.024, -.047, 1.434), (.092, -.034, 1.446), .0075, .0065, k=.020)             # clavicle
    B.cone((.092, -.034, 1.446), (.158, -.004, 1.456), .0065, .0080, k=.022)

    # ---- chest and abdomen
    B.ell((.070, -.070, 1.318), (.070, .030, .050), axis=(.35, 0, 1), normal=(.25, -1, 0), k=.030)  # pectoralis
    B.ell((.128, -.030, 1.372), (.045, .030, .040), axis=(1, 0, .3), normal=(.2, -1, 0), k=.035)     # pec to armpit
    for z, w in ((1.190, .030), (1.145, .030), (1.095, .031)):
        B.ell((.030, -.077, z), (w, .017, .027), k=.022)                                 # rectus abdominis
    B.ell((.026, -.076, 1.010), (.034, .022, .060), k=.030)
    B.cone((.102, -.034, 1.240), (.078, -.060, 1.200), .022, .018, k=.045)               # costal margin
    B.ell((.120, -.006, 1.040), (.026, .060, .050), k=.050)                              # external oblique
    B.ell((.124, -.038, 1.000), (.020, .022, .030), axis=(.5, 0, 1), k=.045)             # iliac spine

    # ---- pelvis
    B.ell((.078, .070, .910), (.076, .062, .080), axis=(-.25, 0, 1), normal=(.15, 1, 0), k=.035)      # gluteus maximus
    B.ell((.134, .022, .965), (.034, .056, .064), axis=(.1, 0, 1), k=.035)               # gluteus medius
    B.cone((0, .020, .866), (0, -.028, .878), .052, .046, k=.045)                        # pelvic floor

    # ---- leg
    B.loft(HIP, ANKLE, FWD, [
        (-.11, .022, .022, .022, .022, 0), (-.06, .056, .052, .058, .054, 0), (.02, .073, .070, .080, .076, 0),
        (.08, .0765, .077, .085, .080, .004), (.16, .0735, .078, .085, .077, .008), (.24, .068, .072, .080, .071, .012),
        (.32, .061, .063, .072, .064, .015), (.39, .054, .055, .062, .056, .018), (.45, .049, .050, .053, .051, .019),
        (.508, .0475, .048, .048, .047, .019), (.55, .0465, .046, .044, .047, .017), (.60, .048, .048, .041, .053, .014),
        (.66, .048, .049, .040, .058, .011), (.73, .044, .045, .038, .054, .008), (.81, .036, .037, .035, .045, .004),
        (.89, .0295, .030, .032, .038, .002), (.95, .0285, .0285, .032, .036, 0), (1.0, .031, .031, .034, .038, 0),
        (1.05, .028, .028, .032, .036, 0)], k=.040, n=2.08)
    B.ell((.131, -.014, .760), (.029, .044, .170), axis=(.11, 0, 1), normal=(.3, -1, 0), k=.055)      # vastus lateralis
    B.ell((.080, -.040, .580), (.022, .022, .055), axis=(.18, 0, 1), k=.040)             # vastus medialis
    B.ell((.108, -.058, .720), (.034, .028, .160), axis=(-.02, -.03, 1), k=.040)         # rectus femoris
    B.ell((.092, .044, .710), (.042, .030, .150), axis=(.02, .12, 1), normal=(0, 1, 0), k=.055)       # hamstrings
    B.cone((.130, .026, .60), (.134, .018, .470), .010, .009, k=.040)                    # biceps femoris tendon
    B.cone((.076, .028, .60), (.077, .018, .470), .010, .009, k=.040)                    # semitendinosus
    B.ell((.103, -.043, .500), (.023, .012, .027), k=.026)                               # patella
    B.cone((.103, -.040, .466), (.104, -.033, .430), .0080, .0085, k=.028)               # patellar tendon
    B.ell((.083, .036, .352), (.027, .029, .080), axis=(.02, -.06, 1), normal=(-.2, 1, 0), k=.032)    # gastrocnemius med.
    B.ell((.125, .036, .370), (.025, .026, .074), axis=(-.04, -.06, 1), normal=(.2, 1, 0), k=.032)    # gastrocnemius lat.
    B.cone((.108, .046, .27), (.110, .052, .045), .0130, .0135, k=.032)                  # Achilles
    B.cone((.095, -.034, .43), (.104, -.006, .12), .008, .007, k=.026)                   # tibia crest

    # ---- foot
    B.ell((.083, .012, .085), (.010, .013, .015), k=.020)                                # medial malleolus
    B.ell((.137, .024, .075), (.0095, .012, .016), k=.020)                               # lateral malleolus
    B.ell((.111, .046, .036), (.030, .036, .037), axis=(0, 0, 1), k=.034)                # heel
    B.cone((.109, -.002, .062), (.114, -.084, .033), .033, .021, k=.034)                 # instep
    B.cone((.117, .025, .026), (.142, -.085, .019), .024, .018, k=.028)                  # lateral border
    B.cone((.099, -.030, .046), (.099, -.112, .022), .020, .0195, k=.028)                # medial arch
    B.ell((.120, -.102, .021), (.043, .030, .019), axis=(0, 0, 1), k=.022)               # ball
    B.ell((.083, .000, .003), (.020, .055, .019), axis=(0, 0, 1), k=.024, mode="sub")    # arch hollow
    toes = [((.0985, -.120), (.1015, -.166), .0155, .0125), ((.1200, -.124), (.1215, -.166), .0115, .0090),
            ((.1355, -.118), (.1375, -.157), .0108, .0085), ((.1490, -.109), (.1515, -.146), .0100, .0080),
            ((.1605, -.097), (.1640, -.132), .0095, .0078)]
    for (x0, y0), (x1, y1), r0, r1 in toes:
        mid = ((x0 + x1) / 2, (y0 + y1) / 2 - .002)
        B.cone((x0, y0, r0 + .004), (*mid, r0 * .96 + .003), r0, (r0 + r1) / 2, k=.010)
        B.cone((*mid, r0 * .96 + .003), (x1, y1, r1), (r0 + r1) / 2, r1, k=.005)

    # ---- arm
    D = UARM_DIR
    up = unit(v(D[2], 0, -D[0])) * -1.0                                                  # outward normal of the arm
    B.ell(SHOULDER + D * .040 + up * .010, (.048, .042, .078), axis=D, normal=up, k=.035)  # deltoid
    B.ell(SHOULDER + v(-.005, -.026, -.010), (.032, .026, .060), axis=D, normal=FWD, k=.028)
    B.loft(SHOULDER, WRIST, FWD, [
        (-.07, .018, .018, .020, .020, 0), (0, .036, .036, .040, .040, 0), (.08, .040, .040, .045, .045, -.003),
        (.18, .0395, .039, .046, .047, -.006), (.30, .037, .036, .045, .044, -.010), (.42, .0335, .033, .038, .038, -.013),
        (.50, .0330, .032, .033, .035, -.014), (.56, .0345, .033, .034, .035, -.0135), (.64, .0365, .036, .040, .037, -.011),
        (.72, .0340, .034, .039, .035, -.008), (.82, .0270, .0275, .033, .030, -.005), (.92, .0205, .021, .0275, .0265, -.002),
        (1.0, .0185, .0185, .0265, .0265, 0), (1.04, .0150, .015, .0240, .0240, 0)], k=.030)
    B.ell(SHOULDER + D * .165 + FWD * .022, (.026, .022, .078), axis=D, normal=FWD, k=.030)           # biceps
    B.ell(SHOULDER + D * .140 - FWD * .024 + up * .006, (.028, .021, .088), axis=D, normal=-FWD, k=.030)  # triceps
    B.ell(ELBOW + v(.005, .026, .004), (.012, .011, .018), axis=D, normal=-FWD, k=.022)  # olecranon
    E = FARM_DIR
    B.ell(ELBOW + E * .055 + FWD * .024 + up * .010, (.020, .016, .075), axis=E, normal=FWD, k=.030)  # brachioradialis
    B.ell(WRIST - E * .012 - FWD * .022 + up * .010, (.007, .007, .009), axis=E, normal=up, k=.010)   # ulna head

    # ---- hand
    W, N, H = HAND_W, HAND_N, HAND_D
    palm = [("index", .0300), ("middle", .0100), ("ring", -.0105), ("pinky", -.0285)]
    for name, w in palm:
        base = FINGERS[name][0]
        B.cone(WRIST + H * .004 + W * w * .52, base - H * .006, .0150, .0125, k=.014)
    B.ell(WRIST + H * .046 - W * .002 - N * .003, (.036, .0135, .044), axis=H, normal=N, k=.014)
    B.ell(WRIST + H * .038 + W * .022 - N * .012, (.015, .013, .030), axis=unit(H + W * .45), normal=N, k=.014)  # thenar
    B.ell(WRIST + H * .044 - W * .024 - N * .009, (.011, .011, .032), axis=H, normal=N, k=.012)       # hypothenar
    for name, pts in FINGERS.items():
        r = FINGER_R[name]
        for i in range(3):
            B.cone(pts[i], pts[i + 1], r[i], r[i + 1], k=.0035)
        for i in (1, 2):
            B.ell(pts[i] + N * .001, (r[i] * .98, r[i] * 1.0, r[i] * .95), axis=H, normal=N, k=.003)
    for i in range(3):
        B.cone(THUMB[i], THUMB[i + 1], THUMB_R[i], THUMB_R[i + 1], k=.010 if i == 0 else .004)

    # ---- neck
    B.loft(v(0, .040, 1.440), v(0, .008, 1.600), FWD, [
        (0, .060, .060, .056, .056), (.3, .0545, .0545, .052, .052), (.6, .0525, .0525, .050, .054),
        (1.0, .053, .053, .048, .060)], k=.030)
    B.cone((.050, .022, 1.600), (.015, -.038, 1.450), .0115, .0090, k=.024)              # sternocleidomastoid
    B.ell((0, -.024, 1.520), (.009, .009, .014), k=.020)                                 # larynx
    B.ell((0, -.062, 1.452), (.013, .016, .014), k=.016, mode="sub")                     # jugular notch

    # ---- shallow furrows that make the torso read as a body
    B.cone((0, .112, 1.02), (0, .134, 1.36), .016, .013, k=.030, mode="sub")             # spinal furrow
    B.cone((0, -.112, 1.375), (0, -.119, 1.27), .008, .010, k=.018, mode="sub")          # sternum
    B.cone((0, -.112, 1.21), (0, -.108, 1.08), .006, .006, k=.014, mode="sub")           # linea alba
    B.ell((0, -.101, 1.050), (.0060, .009, .008), k=.008, mode="sub")                    # navel
    B.cone((0, .142, .965), (0, .140, .870), .006, .009, k=.018, mode="sub")             # gluteal cleft

    head(B)

    # flat soles
    Z = B.ax[2][None, None, :]
    s = (slice(None), slice(None), slice(0, np.searchsorted(B.ax[2], 0.04)))
    B.d[s] = np.maximum(B.d[s], np.broadcast_to(0.001 - Z[:, :, s[2]], B.d[s].shape))
    return B


def head(B):
    # cranium
    B.ell((0, .010, 1.6570), (.0735, .0950, .0935), axis=(0, 0, 1), k=.02)
    B.ell((0, -.026, 1.6780), (.0600, .0580, .0580), axis=(0, 0, 1), k=.030)             # forehead
    # jaw and face mask, centred further forward
    z0, z1 = 1.522, 1.690
    rows = [(1.522, .012, .016, .012), (1.530, .0230, .0320, .024), (1.540, .0315, .0375, .034), (1.552, .0395, .0385, .046),
            (1.567, .0465, .0380, .056), (1.584, .0520, .0378, .060), (1.602, .0560, .0378, .060), (1.622, .0585, .0375, .060),
            (1.642, .0590, .0360, .060), (1.665, .0540, .0320, .055), (1.690, .0300, .0150, .030)]
    B.loft(v(0, -.046, z0), v(0, -.046, z1), FWD, [((z - z0) / (z1 - z0), w, w, f, b) for z, w, f, b in rows], k=.020, n=2.15)
    B.ell((.0460, -.006, 1.5720), (.0090, .0240, .0180), axis=(0, .35, 1), k=.024)       # angle of the jaw
    B.ell((0, -.0790, 1.5390), (.0160, .0085, .0110), k=.014)                            # chin
    B.ell((.0460, -.0580, 1.6220), (.0150, .0140, .0120), axis=(1, .5, .1), normal=(.4, -1, 0), k=.022)  # cheekbone
    B.ell((.0310, -.0860, 1.6460), (.0200, .0150, .0110), axis=(0, 0, 1), k=.016, mode="sub")  # eye socket
    B.cone((.0130, -.0775, 1.6620), (.0440, -.0640, 1.6640), .0060, .0050, k=.016)       # brow ridge
    # nose
    B.cone((0, -.0810, 1.6560), (0, -.0960, 1.6160), .0062, .0075, k=.014)
    B.ell((0, -.0985, 1.6115), (.0078, .0080, .0068), k=.008)
    B.ell((.0085, -.0870, 1.6085), (.0060, .0090, .0062), k=.010)                        # ala
    B.ell((.0055, -.0900, 1.6020), (.0024, .0040, .0022), k=.004, mode="sub")            # nostril
    # closed eyes
    B.ell((.0315, -.0640, 1.6440), (.0135, .0125, .0115), k=.007)
    B.cone((.0200, -.0750, 1.6408), (.0315, -.0772, 1.6385), .0011, .0012, k=.0040, mode="sub")       # lash line
    B.cone((.0315, -.0772, 1.6385), (.0430, -.0710, 1.6405), .0012, .0011, k=.0040, mode="sub")
    # mouth
    B.ell((0, -.0770, 1.5790), (.0240, .0110, .0160), k=.016)                            # muzzle
    B.cone((.0030, -.0880, 1.5842), (.0180, -.0820, 1.5797), .0046, .0022, k=.007)       # upper lip
    B.cone((0, -.0862, 1.5732), (.0165, -.0815, 1.5765), .0050, .0026, k=.006)           # lower lip
    B.cone((0, -.0925, 1.5790), (.0195, -.0840, 1.5787), .0012, .0008, k=.0040, mode="sub")           # lip line
    B.ell((0, -.0930, 1.5580), (.0150, .0060, .0050), k=.010, mode="sub")                # mentolabial fold
    B.cone((0, -.0960, 1.5990), (0, -.0940, 1.5900), .0022, .0022, k=.006, mode="sub")   # philtrum
    # ear
    ax = unit(v(.05, .22, 1))
    nr = unit(v(1, -.40, 0))
    B.ell((.0725, .0130, 1.6350), (.0165, .0070, .0300), axis=ax, normal=nr, k=.008)
    B.ell((.0800, .0090, 1.6390), (.0100, .0052, .0190), axis=ax, normal=nr, k=.006, mode="sub")
    B.ell((.0715, -.0010, 1.6300), (.0040, .0045, .0070), axis=ax, normal=nr, k=.006)    # tragus


def to_mesh(B, name):
    d = np.concatenate([B.d[::-1], B.d], axis=0)
    g = openvdb.FloatGrid(0.06)
    g.copyFromArray(d, tolerance=0.0)
    n = B.d.shape[0]
    h = B.h
    pts, quads = g.convertToQuads(isovalue=0.0)
    pts = np.asarray(pts, dtype=np.float64)
    pts[:, 0] = (pts[:, 0] - n + 0.5) * h
    pts[:, 1] = B.lo[1] + (pts[:, 1] + 0.5) * h
    pts[:, 2] = B.lo[2] + (pts[:, 2] + 0.5) * h
    q = np.asarray(quads)
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts.tolist(), [], q[:, ::-1].tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def keep_largest(ob):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    seen, best = set(), []
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        stack, isl = [f0], []
        seen.add(f0.index)
        while stack:
            f = stack.pop()
            isl.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
        if len(isl) > len(best):
            best = isl
    keep = set(best)
    drop = [f for f in bm.faces if f not in keep]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(ob.data)
    print("ISLAND faces", len(best), "dropped", len(drop), "nonmanifold edges", bad, "volume L", round(bm.calc_volume() * 1000, 1))
    bm.free()


def activate(ob):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    out = a[0]
    h = float(a[1]) / 1000 if len(a) > 1 else 0.003
    faces = int(a[2]) if len(a) > 2 else 0
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    t = time.time()
    B = sculpt(h)
    print("SCULPT", B.d.shape, round(time.time() - t, 1))
    hi = to_mesh(B, "Body_sculpt")
    keep_largest(hi)
    activate(hi)
    sm = hi.modifiers.new("sm", "CORRECTIVE_SMOOTH" if False else "SMOOTH")
    sm.factor, sm.iterations = 0.5, 5
    bpy.ops.object.modifier_apply(modifier="sm")
    bpy.ops.object.shade_smooth()
    print("HI", len(hi.data.polygons), round(time.time() - t, 1))
    if faces:
        lo = hi.copy()
        lo.data = hi.data.copy()
        lo.name = lo.data.name = "Body"
        bpy.context.collection.objects.link(lo)
        activate(lo)
        # every region gets its own point budget, so the face and fingers stay crisp
        # and the torso and limbs keep enough points to bend smoothly
        def regions():
            n = len(lo.data.vertices)
            co = np.empty(n * 3)
            lo.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            x, z = np.abs(co[:, 0]), co[:, 2]
            along = (np.c_[x, co[:, 1], z] - WRIST) @ HAND_D
            r = np.zeros(n, int)
            r[z > 1.535] = 1
            r[(along > .005) & (x > .45)] = 2
            r[z < .075] = 3
            return r
        budget = {0: .52, 1: .19, 2: .22, 3: .07}
        for reg, share in budget.items():
            r = regions()
            sel = r == reg
            ratio = min(1.0, faces / 2 * share / sel.sum())
            me = lo.data
            vs = np.empty(len(me.loops), int)
            me.loops.foreach_get("vertex_index", vs)
            starts = np.empty(len(me.polygons), int)
            me.polygons.foreach_get("loop_start", starts)
            fsel = np.logical_and.reduceat(sel[vs], starts)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_mode(type="FACE")
            bpy.ops.mesh.select_all(action="DESELECT")
            bpy.ops.object.mode_set(mode="OBJECT")
            me.polygons.foreach_set("select", fsel)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.decimate(ratio=float(ratio), use_symmetry=True, symmetry_axis="X")
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.shade_smooth()
        print("HI REDUCED", len(lo.data.polygons), "verts", len(lo.data.vertices), "per region", np.bincount(regions()).tolist(), round(time.time() - t, 1))
        keep_largest(lo)
    bpy.ops.wm.save_as_mainfile(filepath=out)


main()
