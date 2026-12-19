"""Turn YOLO hand keypoints (21 per hand) into gesture features."""

import math
import numpy as np

WRIST = 0
THUMB = [1, 2, 3, 4]
INDEX = [5, 6, 7, 8]
MIDDLE = [9, 10, 11, 12]
RING = [13, 14, 15, 16]
PINKY = [17, 18, 19, 20]
TIPS = [4, 8, 12, 16, 20]
PIPS = [2, 6, 10, 14, 18]
FINGERS = [THUMB, INDEX, MIDDLE, RING, PINKY]


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


class Hand:
    def __init__(self, kp, conf=None):
        self.kp = np.asarray(kp, dtype=np.float64)
        self.conf = conf
        self.wrist = self.kp[WRIST]
        self.palm = self.kp[MIDDLE[0]]
        self.palm_size = max(_d(self.wrist, self.palm), 1.0)
        self.pinch_dist = _d(self.kp[4], self.kp[8])
        self.pinch = self.pinch_dist / self.palm_size
        self.extended = [self._is_extended(f) for f in FINGERS]
        self.n_extended = sum(self.extended)
        # hand direction: wrist -> middle MCP; roll: pinky MCP -> index MCP
        dx, dy = self.palm[0] - self.wrist[0], self.palm[1] - self.wrist[1]
        self.point_angle = math.atan2(dy, dx)
        rx, ry = self.kp[INDEX[0]][0] - self.kp[PINKY[0]][0], self.kp[INDEX[0]][1] - self.kp[PINKY[0]][1]
        self.roll = math.atan2(ry, rx)
        self.grab = self.pinch < 0.42
        self.open = (self.n_extended >= 4) and (self.pinch > 0.65)
        self.fist = self.n_extended == 0

    def _is_extended(self, chain):
        tip = self.kp[chain[-1]]
        pip = self.kp[chain[-2]]
        if chain is THUMB:
            return _d(tip, self.kp[PINKY[0]]) > _d(pip, self.kp[PINKY[0]]) * 1.25
        return _d(tip, self.wrist) > _d(pip, self.wrist) * 1.12

    def palm_center(self):
        return self.kp[[WRIST, INDEX[0], MIDDLE[0], RING[0], PINKY[0]]].mean(axis=0)

    def pinch_point(self):
        return (self.kp[4] + self.kp[8]) / 2.0

    def label(self):
        if self.grab:
            return "PINCH"
        if self.open:
            return "OPEN PALM"
        if self.fist:
            return "FIST"
        return "HAND"


def parse_hands(result, min_conf=0.35):
    hands = []
    if result.keypoints is None or result.boxes is None:
        return hands
    kps = result.keypoints.xy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    for kp, c in zip(kps, confs):
        if c < min_conf:
            continue
        hands.append(Hand(kp, float(c)))
    return hands


class GestureState:
    """Smooths gesture inputs into stable hologram parameters."""

    def __init__(self, w, h):
        self.center = np.array([w * 0.5, h * 0.5], dtype=np.float64)
        self.scale = min(w, h) * 0.26
        self.yaw = 0.40
        self.pitch = -0.22
        self.roll = 0.0
        self.explode = 0.0
        self.t = 0.0
        self.last_pinch = None
        self.status = "no hand"

    def _ema(self, cur, target, a):
        return cur + (target - cur) * a

    def update(self, hands, w, h, dt=1 / 30.0):
        self.t += dt
        base_scale = min(w, h) * 0.26
        target_scale, target_center = None, None
        target_explode = self.explode
        target_yaw, target_pitch, target_roll = self.yaw, self.pitch, self.roll
        a_scale = 0.12

        if len(hands) >= 2:
            a_, b_ = hands[0], hands[1]
            pa, pb = a_.palm_center(), b_.palm_center()
            spread = _d(pa, pb) / max((a_.palm_size + b_.palm_size) / 2.0, 1.0)
            target_scale = base_scale * float(np.clip(spread * 0.60, 0.60, 1.30))
            target_center = (pa + pb) / 2.0
            target_roll = self._ema(self.roll, -(a_.roll + b_.roll) / 2.0 - math.pi / 2, 0.15)
            target_explode = 1.0 if (a_.open or b_.open) else 0.0
            self.status = "two hands: scale / explode"
        elif len(hands) == 1:
            hd = hands[0]
            self.status = hd.label()
            if hd.grab:
                pc = hd.pinch_point()
                if self.last_pinch is not None:
                    dx = pc[0] - self.last_pinch[0]
                    dy = pc[1] - self.last_pinch[1]
                    target_yaw = self.yaw + dx * 0.010
                    target_pitch = float(np.clip(self.pitch + dy * 0.006, -0.9, 0.9))
                self.last_pinch = pc
                target_center = pc
                target_roll = self._ema(self.roll, -hd.roll - math.pi / 2, 0.18)
                target_scale = base_scale * float(np.clip(0.55 / max(hd.pinch, 0.15), 0.65, 1.25))
                a_scale = 0.25
            else:
                self.last_pinch = None
                target_center = hd.palm_center()
                if hd.open:
                    target_explode = 1.0
                elif hd.fist:
                    target_explode = 0.0
        else:
            self.last_pinch = None
            self.status = "no hand"
            target_yaw = self.yaw + dt * 0.35
            target_explode = 0.0

        if target_center is not None:
            self.center = self._ema(self.center, np.asarray(target_center), 0.20)
        if target_scale is not None:
            self.scale = self._ema(self.scale, target_scale, a_scale)
        self.yaw = self._ema(self.yaw, target_yaw, 0.15)
        self.pitch = self._ema(self.pitch, target_pitch, 0.15)
        self.roll = self._ema(self.roll, target_roll, 0.15)
        self.explode = self._ema(self.explode, target_explode, 0.10)
        return self
