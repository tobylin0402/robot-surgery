"""掌心位置、方向與手勢。"""
import math
from collections import deque

import cv2
import numpy as np

from scrub_robot.config import *
from scrub_robot.common import *

def to_center(px, py, w, h):
    """影像像素座標 → 中心座標系 (X 右正、Y 上正) 與正規化座標"""
    cx, cy = w / 2.0, h / 2.0
    x, y = px - cx, cy - py
    return x, y, x / cx, y / cy


def palm_center_polygon(pts):
    """掌心多邊形面積中心（鞋帶公式）；手側立面積趨近 0 時退回平均"""
    poly = np.array([pts[i] for i in PALM_POLY_IDS], dtype=float)
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-3:
        return poly.mean(axis=0)
    return np.array([((x + x1) * cross).sum() / (6 * area), ((y + y1) * cross).sum() / (6 * area)])


def check_hukou(p, palm_len):
    """虎口是否張開、掌心是否被手指蓋住 → (可放置, 原因)"""
    gap = float(np.linalg.norm(p[4] - p[5])) / (palm_len + 1e-6)
    if gap < HUKOU_GAP_RATIO:
        return False, "虎口閉合"
    poly = p[PALM_POLY_IDS].reshape(-1, 1, 2).astype(np.float32)
    for i in COVER_IDS:
        if cv2.pointPolygonTest(poly, (float(p[i][0]), float(p[i][1])), False) > 0:
            return False, "手指蓋住掌心"
    return True, "OK"


def analyze_palm(pts, label, mirror, flip_side=False, check_side=True, center=None):
    """手掌姿態：放置向量（掌心→虎口）、角度、各項檢查（沿用程式 B）"""
    p = np.asarray(pts, dtype=float)
    wrist = p[0]
    main_img = p[[5, 9, 13, 17]].mean(axis=0) - wrist
    vec_img = p[5] - p[17]
    palm_len = float(np.linalg.norm(main_img))
    width = float(np.linalg.norm(vec_img))
    main = np.array([main_img[0], -main_img[1]])
    vec = np.array([vec_img[0], -vec_img[1]])
    hukou = (1.0 - HUKOU_W) * p[2] + HUKOU_W * p[5]
    dir_img = hukou - (np.asarray(center, dtype=float) if center is not None else p[[0, 5, 9, 13, 17]].mean(axis=0))
    dvec = np.array([dir_img[0], -dir_img[1]])
    dn = float(np.linalg.norm(dvec))
    unit = dvec / dn if dn > 1e-6 else np.array([1.0, 0.0])
    cos_a = float(np.dot(main, vec) / (palm_len * width + 1e-6))
    ortho_dev = abs(math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0))) - 90.0)
    ratio = width / (palm_len + 1e-6)
    open_ok, open_reason = check_hukou(p, palm_len)
    a, b = p[5] - wrist, p[17] - wrist
    cross = a[0] * b[1] - a[1] * b[0]
    expected = -1.0 if label == "Right" else 1.0
    if mirror:
        expected = -expected
    if flip_side:
        expected = -expected
    palm_side = (cross * expected > 0) if check_side else True
    checks = {"size": palm_len >= MIN_PALM_LEN, "open": open_ok, "palm_side": bool(palm_side),
              "flat": ratio >= FLAT_RATIO, "ortho": ortho_dev <= ORTHO_TOL}
    return dict(unit=unit, palm_len=palm_len, checks=checks, open_reason=open_reason,
                hukou=(float(hukou[0]), float(hukou[1])))


class OneEuro:
    """One Euro Filter：靜止時平滑、快速移動時低延遲（沿用程式 B）"""

    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev, self.dx_prev, self.t_prev = None, 0.0, None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        a = self._alpha(self.min_cutoff + self.beta * abs(dx_hat), dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class PointFilter:
    def __init__(self, min_cutoff):
        self.fx, self.fy = OneEuro(min_cutoff), OneEuro(min_cutoff)

    def set_cutoff(self, c):
        self.fx.min_cutoff = self.fy.min_cutoff = c

    def __call__(self, p, t):
        return np.array([self.fx(p[0], t), self.fy(p[1], t)])


class PalmStabilizer:
    """最近 STABLE_FRAMES 幀的位置與角度都在容許範圍內 → stable（沿用程式 B）"""

    def __init__(self):
        self.hist = deque(maxlen=STABLE_FRAMES)

    def update(self, center, angle, palm_len, valid):
        if not valid:
            self.hist.clear()
            return 0.0, False
        self.hist.append((float(center[0]), float(center[1]), float(angle)))
        arr = np.array(self.hist)
        pos_dev = np.linalg.norm(arr[:, :2] - arr[:, :2].mean(axis=0), axis=1).max()
        mean_ang = circ_mean_deg(arr[:, 2])
        ang_dev = max(abs(wrap_deg(a - mean_ang)) for a in arr[:, 2])
        if pos_dev > max(POS_TOL_RATIO * palm_len, 3.0) or ang_dev > ANG_TOL:
            last = self.hist[-1]
            self.hist.clear()
            self.hist.append(last)
        n = len(self.hist)
        return n / STABLE_FRAMES, n == STABLE_FRAMES


def _angle3(a, b, c):
    """以 b 為頂點的 3D 夾角（度）"""
    ba, bc = a - b, c - b
    m = np.linalg.norm(ba) * np.linalg.norm(bc)
    if m < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(ba, bc) / m, -1.0, 1.0))))


def classify_grip_gesture(p3):
    """
    握拳 / 張開（沿用程式 A 的四指彎曲判斷）
    p3：21×3 像素尺度座標 (x·W, y·H, z·W)。至少 3 指彎曲 → "fist"；至少 3 指伸直 → "open"
    """
    wrist = p3[0]
    scale = max(float(np.linalg.norm((p3[9] - wrist)[:2])), 1e-4)
    extended = curled = 0
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        ang = _angle3(p3[mcp], p3[pip], p3[tip])
        d_tip = float(np.linalg.norm((p3[tip] - wrist)[:2])) / scale
        d_pip = float(np.linalg.norm((p3[pip] - wrist)[:2])) / scale
        if ang > 150 and d_tip > d_pip * 1.15:
            extended += 1
        if ang < 120 or d_tip < d_pip * 1.05:
            curled += 1
    if curled >= 3:
        return "fist"
    if extended >= 3:
        return "open"
    return None