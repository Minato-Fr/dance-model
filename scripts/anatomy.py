"""Shared landmarks (metres, Z up, character faces -Y, its left side is +X).

Both the body surface and the skeleton are built from these joints, so bones
always sit where the anatomy says they should.
"""
import numpy as np


def v(*a):
    return np.array(a, dtype=np.float64)


def unit(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.linalg.norm(a)


HEIGHT = 1.75

# --- spine -------------------------------------------------------------
SPINE = {
    "pelvis": v(0, 0.015, 0.955),
    "spine_01": v(0, 0.022, 1.005),
    "spine_02": v(0, 0.018, 1.065),
    "spine_03": v(0, 0.022, 1.135),
    "spine_04": v(0, 0.036, 1.225),
    "spine_05": v(0, 0.044, 1.325),
    "neck_01": v(0, 0.036, 1.470),
    "neck_02": v(0, 0.022, 1.522),
    "head": v(0, 0.010, 1.572),
    "head_end": v(0, 0.010, 1.750),
}

# --- leg (left) --------------------------------------------------------
HIP = v(0.094, 0.008, 0.915)
KNEE = v(0.103, -0.004, 0.492)
ANKLE = v(0.110, 0.022, 0.082)
BALL = v(0.122, -0.108, 0.024)
TOE = v(0.128, -0.182, 0.016)

# --- arm (left) --------------------------------------------------------
CLAV = v(0.022, -0.012, 1.432)
SHOULDER = v(0.170, 0.014, 1.424)
_a = np.radians(48)
UARM_DIR = v(np.cos(_a), 0, -np.sin(_a))
ELBOW = SHOULDER + 0.285 * UARM_DIR
FARM_DIR = unit(v(0.655, -0.11, -0.749))
WRIST = ELBOW + 0.245 * FARM_DIR

# hand frame: D along the hand, W towards the thumb (forward), N out of the back of the hand
HAND_D = unit(v(0.640, -0.09, -0.763))
HAND_W = unit(v(0, -1, 0) - np.dot(v(0, -1, 0), HAND_D) * HAND_D)
HAND_N = np.cross(HAND_D, HAND_W)
if HAND_N[2] < 0:
    HAND_N = -HAND_N


def _finger(base_w, base_d, fan_deg, lengths, curl_deg, base_n=0.0):
    f = np.radians(fan_deg)
    p = WRIST + HAND_D * base_d + HAND_W * base_w + HAND_N * base_n
    side = HAND_D * np.cos(f) + HAND_W * np.sin(f)
    pts, ang = [p], 0.0
    for L in lengths:
        ang += np.radians(curl_deg)
        d = side * np.cos(ang) - HAND_N * np.sin(ang)
        p = p + d * L
        pts.append(p)
    return pts


FINGERS = {
    "index": _finger(0.0300, 0.092, 5.0, (0.043, 0.025, 0.021), 7),
    "middle": _finger(0.0095, 0.095, 1.0, (0.047, 0.029, 0.022), 7),
    "ring": _finger(-0.0110, 0.091, -3.5, (0.043, 0.027, 0.022), 8),
    "pinky": _finger(-0.0300, 0.084, -9.0, (0.034, 0.020, 0.019), 9),
}
FINGER_R = {
    "index": (0.0100, 0.0094, 0.0085, 0.0070),
    "middle": (0.0102, 0.0096, 0.0087, 0.0071),
    "ring": (0.0097, 0.0091, 0.0083, 0.0068),
    "pinky": (0.0086, 0.0080, 0.0073, 0.0061),
}


def _thumb():
    p = WRIST + HAND_D * 0.020 + HAND_W * 0.018 - HAND_N * 0.008
    dirs = [(0.74, 0.60, -0.30), (0.84, 0.48, -0.25), (0.92, 0.34, -0.20)]
    pts = [p]
    for (d, w, n), L in zip(dirs, (0.044, 0.033, 0.026)):
        p = p + unit(HAND_D * d + HAND_W * w + HAND_N * n) * L
        pts.append(p)
    return pts


THUMB = _thumb()
THUMB_R = (0.0150, 0.0112, 0.0098, 0.0078)
