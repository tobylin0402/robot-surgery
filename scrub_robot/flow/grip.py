"""握住判定與中立區監看。"""
import math
from collections import deque

import cv2
import numpy as np

from scrub_robot.config import *
from scrub_robot.common import *

def handle_corners_mm(x, y, yaw, margin=0.0):
    """手把矩形四角（桌面 mm）：中心 = 夾爪 TCP，長軸方向 = yaw；margin = 四周外擴"""
    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    n = np.array([-u[1], u[0]])
    c = np.array([x, y])
    a, b = HANDLE_LEN_MM / 2.0 + margin, HANDLE_W_MM / 2.0 + margin
    return [c + a * u + b * n, c - a * u + b * n, c - a * u - b * n, c + a * u - b * n]


def poly_area(poly):
    p = np.asarray(poly, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def convex_overlap_ratio(hull, poly):
    """|hull ∩ poly| / |poly|（兩個都是凸多邊形 → cv2.intersectConvexConvex）"""
    if hull is None or len(hull) < 3:
        return 0.0
    a = poly_area(poly)
    if a < 1e-6:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(np.asarray(hull, dtype=np.float32), np.asarray(poly, dtype=np.float32))
    except cv2.error:
        return 0.0
    return float(max(0.0, inter)) / a


def point_in_hull(hull, pt):
    if hull is None or len(hull) < 3:
        return False
    return cv2.pointPolygonTest(np.asarray(hull, dtype=np.float32).reshape(-1, 1, 2),
                                (float(pt[0]), float(pt[1])), False) >= 0


class NeutralMonitor:
    def __init__(self):
        self.tracks = []          # {"name", "hist": deque[(t, x, y)], "t0", "last", "det"}
        self.offers = []          # 機器人放到中立區、等醫師拿的器械
        self.cooldowns = []

    def offer(self, name, px, t):
        self.offers.append({"name": name, "px": np.asarray(px, dtype=float), "t0": t, "seen": t})

    def cooldown(self, name, px, t):
        self.cooldowns.append({"name": name, "px": np.asarray(px, dtype=float), "until": t + NEUTRAL_COOLDOWN_SEC})

    @staticmethod
    def _near(items, name, px, r=NEUTRAL_MATCH_PX):
        return any(o["name"] == name and float(np.linalg.norm(o["px"] - px)) < r for o in items)

    def update(self, perc, t):
        dets = [d for d in perc.insts if d.zone == NEUTRAL_ZONE]
        for o in self.offers:
            if any(d.name == o["name"] and float(np.linalg.norm(d.center_px - o["px"])) < NEUTRAL_MATCH_PX
                   for d in dets):
                o["seen"] = t
        kept = [o for o in self.offers if t - max(o["seen"], o["t0"] + OFFER_GRACE_SEC) < OFFER_GONE_SEC]
        gone = [o["name"] for o in self.offers if o not in kept]      # 機器人放的器械不見了 → 醫師拿走了
        self.offers = kept
        self.cooldowns = [c for c in self.cooldowns if c["until"] > t]
        for d in dets:
            best, bd = None, NEUTRAL_MATCH_PX
            for tr in self.tracks:
                if tr["name"] != d.name:
                    continue
                dist = float(np.linalg.norm(np.array(tr["hist"][-1][1:]) - d.center_px))
                if dist < bd:
                    best, bd = tr, dist
            if best is None:
                best = {"name": d.name, "hist": deque(), "t0": t}
                self.tracks.append(best)
            best["hist"].append((t, float(d.center_px[0]), float(d.center_px[1])))
            best["last"], best["det"] = t, d
            while best["hist"] and best["hist"][0][0] < t - NEUTRAL_STABLE_SEC - 0.5:
                best["hist"].popleft()
        self.tracks = [tr for tr in self.tracks if t - tr["last"] <= 0.5]
        return gone

    def candidate(self, perc, t):
        for tr in self.tracks:
            if t - tr["t0"] < NEUTRAL_STABLE_SEC:
                continue
            pts = np.array([(x, y) for tt, x, y in tr["hist"] if tt >= t - NEUTRAL_STABLE_SEC])
            if len(pts) < 3:
                continue
            if float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max()) > NEUTRAL_STILL_PX:
                continue
            c = tr["det"].center_px
            if any(float(np.linalg.norm(hd.center_px - c)) < NEUTRAL_HAND_CLEAR_PX or point_in_hull(hd.hull_px, c)
                   for hd in (perc.hands_all or perc.hands)):     # 安全：所有區域的手都算（中立區的手不畫，但要看）
                continue
            if self._near(self.offers, tr["name"], c) or self._near(self.cooldowns, tr["name"], c):
                continue
            return tr["det"]
        return None