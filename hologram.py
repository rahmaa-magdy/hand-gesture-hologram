"""Software 3D renderer for the arc-reactor hologram (OpenCV + NumPy only)."""

import math
import numpy as np
import cv2

CYAN = (255, 210, 90)      # BGR
BLUE = (255, 160, 40)
WHITE = (255, 255, 235)
AMBER = (120, 190, 255)


def _ring(r, n, z=0.0, phase=0.0):
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + phase
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], axis=1)


def _edges_loop(n, offset=0):
    return [(offset + i, offset + (i + 1) % n) for i in range(n)]


class Part:
    def __init__(self, name, points, edges, color, explode_dir, dot=1):
        self.name = name
        self.points = np.asarray(points, dtype=np.float64)
        self.edges = list(edges)
        self.color = color
        d = np.asarray(explode_dir, dtype=np.float64)
        self.explode_dir = np.tile(d, (len(self.points), 1)) if d.ndim == 1 else d
        self.dot = dot


def build_model():
    """Arc reactor: outer ring, coils, inner ring, triangle plate, core, spokes."""
    parts = []
    d = lambda a, r=1.0, z=0.0: np.array([r * math.cos(a), r * math.sin(a), z])

    outer = _ring(1.0, 72)
    radial = lambda pts, k, z=0.0: np.stack([pts[:, 0] * k, pts[:, 1] * k, np.full(len(pts), z)], axis=1)
    parts.append(Part("outer_ring", outer, _edges_loop(72), CYAN, radial(outer, 0.30, 0.15), dot=2))

    inner = _ring(0.66, 48)
    parts.append(Part("inner_ring", inner, _edges_loop(48), BLUE, radial(inner, 0.22, -0.05), dot=2))

    coil_pts, coil_edges = [], []
    for i in range(10):
        a = i * 2.0 * math.pi / 10.0
        base = len(coil_pts)
        w, h, dz = 0.075, 0.16, 0.06
        ux = np.array([math.cos(a), math.sin(a), 0.0])
        uy = np.array([-math.sin(a), math.cos(a), 0.0])
        c = d(a, 0.855, 0.0)
        for sx, sy, sz in [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                           (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]:
            coil_pts.append(c + ux * (sx * w) + uy * (sy * h) + np.array([0, 0, sz * dz]))
        for a_, b_ in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                       (0, 4), (1, 5), (2, 6), (3, 7)]:
            coil_edges.append((base + a_, base + b_))
    coil_dir = np.array([[0.30 * math.cos((i // 8) * 2 * math.pi / 10),
                          0.30 * math.sin((i // 8) * 2 * math.pi / 10), 0.10] for i in range(len(coil_pts))])
    parts.append(Part("coils", coil_pts, coil_edges, AMBER, coil_dir, dot=1))

    tri = np.array([d(math.pi / 2 + i * 2 * math.pi / 3, 0.34, 0.0) for i in range(3)])
    parts.append(Part("plate", tri, [(0, 1), (1, 2), (2, 0)], CYAN, np.array([0, 0, -0.30]), dot=2))

    core = _ring(0.13, 28, 0.0)
    parts.append(Part("core", core, _edges_loop(28), WHITE, np.array([0, 0, -0.45]), dot=3))

    spoke_pts, spoke_edges = [], []
    for i in range(10):
        a = i * 2.0 * math.pi / 10.0 + math.pi / 10.0
        base = len(spoke_pts)
        spoke_pts.extend([d(a, 0.13, 0.0), d(a, 0.66, 0.0)])
        spoke_edges.append((base, base + 1))
    parts.append(Part("spokes", spoke_pts, spoke_edges, BLUE, radial(np.array(spoke_pts), 0.10), dot=1))
    return parts


MODEL = build_model()


def rotation(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _project(points, R, scale, center, focal=3.2):
    p = points @ R.T
    k = focal / (focal + p[:, 2])
    xy = p[:, :2] * k[:, None] * scale + np.asarray(center, dtype=np.float64)
    return xy, p[:, 2]


def _draw(frame, center, scale, yaw, pitch, roll, explode, t, bg_dim):
    h, w = frame.shape[:2]
    R = rotation(yaw, pitch, roll)
    layer = np.zeros((h, w, 3), np.uint8)
    prims = []

    for part in MODEL:
        pts = part.points + part.explode_dir * explode
        xy, z = _project(pts, R, scale, center)
        for i, j in part.edges:
            prims.append(("line", float((z[i] + z[j]) / 2), xy[i], xy[j], part.color, 1))
        for (x, y), zz in zip(xy, z):
            prims.append(("dot", float(zz), (x, y), None, part.color, part.dot))

    rng = np.random.default_rng(7)
    base = rng.uniform(0, 2 * math.pi, 90)
    rad = rng.uniform(1.05, 1.55, 90)
    zz = rng.uniform(-0.6, 0.6, 90)
    sp = np.stack([rad * np.cos(base + t * 0.6), rad * np.sin(base + t * 0.6), zz], axis=1)
    sxy, sz = _project(sp, R, scale, center)
    for (x, y), d_ in zip(sxy, sz):
        prims.append(("dot", float(d_) + 0.6, (x, y), None, (200, 170, 90), 1))

    prims.sort(key=lambda p: -p[1])
    for kind, depth, a, b, color, size in prims:
        shade = float(np.clip(1.0 - (depth + 1.2) * 0.20, 0.5, 1.0))
        col = tuple(int(c * shade) for c in color)
        if kind == "line":
            cv2.line(layer, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 1, cv2.LINE_AA)
        else:
            cv2.circle(layer, (int(a[0]), int(a[1])), int(size), col, -1, cv2.LINE_AA)

    glow = cv2.GaussianBlur(layer, (0, 0), max(2.2, scale * 0.05))
    halo = cv2.GaussianBlur(layer, (0, 0), max(7.0, scale * 0.18))

    if bg_dim >= 0.999:
        out = frame.astype(np.float32)
    else:
        sw, sh = max(2, w // 4), max(2, h // 4)
        mask = np.zeros((sh, sw), np.uint8)
        cv2.circle(mask, (int(center[0] / 4), int(center[1] / 4)), max(4, int(scale * 1.5 / 4)), 255, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(2.0, scale * 0.45 / 4))
        mask = cv2.resize(mask, (w, h)).astype(np.float32) / 255.0
        out = frame.astype(np.float32) * (1.0 - (1.0 - bg_dim) * mask[:, :, None])
    out += layer.astype(np.float32)
    out += glow.astype(np.float32) * 1.35
    out += halo.astype(np.float32) * 1.0

    # pulsing core
    cx, cy = _project(np.zeros((1, 3)), R, scale, center)[0][0]
    pulse = 0.55 + 0.25 * math.sin(t * 3.0)
    disc = np.zeros((h, w), np.uint8)
    cv2.circle(disc, (int(cx), int(cy)), max(2, int(scale * 0.10)), 255, -1)
    disc = cv2.GaussianBlur(disc, (0, 0), max(2.0, scale * 0.05)).astype(np.float32) / 255.0
    for c in range(3):
        out[:, :, c] += disc * 255 * pulse * (0.9 if c < 2 else 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def render(frame, center, scale, yaw, pitch, roll, explode, t=0.0, bg_dim=0.30):
    """Draw the hologram on `frame` (BGR uint8) with additive glow. Returns a new frame."""
    h, w = frame.shape[:2]
    ss = 0.5 if min(h, w) > 640 else 1.0
    if ss < 1.0:
        small = cv2.resize(frame, (int(w * ss), int(h * ss)), interpolation=cv2.INTER_AREA)
        out = _draw(small, (center[0] * ss, center[1] * ss), scale * ss,
                    yaw, pitch, roll, explode, t, bg_dim)
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    return _draw(frame, center, scale, yaw, pitch, roll, explode, t, bg_dim)


def scene_background(h, w, t=0.0):
    """Dark dotted floor, echoing the reference clip's particle grid."""
    img = np.zeros((h, w, 3), np.uint8)
    horizon = int(h * 0.42)
    ys, xs = np.mgrid[horizon:h:26, 0:w:26]
    for y, x in zip(ys.ravel(), xs.ravel()):
        depth = (y - horizon) / max(1, h - horizon)
        v = int(18 + 60 * depth)
        cv2.circle(img, (int(x), int(y)), 1, (v, int(v * 0.9), int(v * 0.7)), -1)
    return img
