"""把每一幀的手與器械整理成流程看得懂的資料。"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from scrub_robot.config import *
from scrub_robot.common import *
from scrub_robot.vision.palm import *
from scrub_robot.vision.instrument import *

@dataclass
class HandObs:
    label: str
    center_px: np.ndarray            # 平滑後掌心（影像像素）
    pts_px: object                   # 21×2 或 None（Mock）
    hull_px: object                  # 手的凸包 N×2（float32）
    palm_len: float
    angle: float                     # 掌心→虎口 角度（中心座標系：Y 向上，逆時針為正）
    checks: dict
    open_reason: str
    stable: bool
    progress: float
    ready: bool                      # 檢查全過且穩定
    gesture: object                  # "fist" / "open" / None
    zone: str
    hukou_px: object = None

    @property
    def state_text(self):
        c = self.checks
        if not c.get("size", True):
            return "手太遠"
        if not c.get("open", True):
            return "請張開虎口" if self.open_reason == "虎口閉合" else "手指蓋住掌心"
        if not c.get("palm_side", True):
            return "看到手背，請手心朝上"
        if not c.get("flat", True):
            return "手掌側立"
        if not c.get("ortho", True):
            return "偵測不穩"
        if not self.stable:
            return f"穩定中 {int(self.progress * 100)}%"
        return "可放置"


@dataclass
class InstObs:
    name: str                        # YOLO 類別
    spec: object                     # InstSpec 或 None
    conf: float
    center_px: np.ndarray
    angle: object                    # 中心座標系角度（Y 向上）或 None
    has_head: bool
    kpts: np.ndarray
    kconf: np.ndarray
    box: list
    zone: str
    n_vis: int = 0


@dataclass
class Perception:
    t: float
    w: int
    h: int
    hands: list = field(default_factory=list)       # 只有遞交區（HAND_ZONES）的手：流程與畫面用這個
    insts: list = field(default_factory=list)
    inst_mock: bool = False
    hand_mock: bool = False
    hands_all: list = field(default_factory=list)   # 所有偵測到的手（不畫）：中立區自動收的安全檢查、提示文字用

    @classmethod
    def empty(cls, t, w=FRAME_W, h=FRAME_H):
        return cls(t=t, w=w, h=h)

    @classmethod
    def from_hands(cls, t, w, h, hands_all, insts, **kw):
        """把所有手分成「遞交區的手」與「全部的手」"""
        hands_all = list(hands_all)
        return cls(t=t, w=w, h=h, hands=[hd for hd in hands_all if hd.zone in HAND_ZONES], insts=insts,
                   hands_all=hands_all, **kw)

    def blind(self, t):
        """影像停住時：保留尺寸，手與器械清空"""
        return Perception(t=t, w=self.w, h=self.h, inst_mock=self.inst_mock, hand_mock=self.hand_mock)


def inst_obs_from_det(d, w, h):
    c = np.asarray(d["center_img"], dtype=float)
    return InstObs(name=d["name"], spec=SPEC_BY_YOLO.get(d["name"]), conf=float(d["conf"]), center_px=c,
                   angle=d["angle"], has_head=bool(d["has_head"]), kpts=np.asarray(d["kpts"]),
                   kconf=np.asarray(d["kconf"]), box=list(d["box"]), zone=zone_of(c[0] / w, c[1] / h),
                   n_vis=int(d.get("n_vis", 0)))


def circle_poly(c, r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], axis=1).astype(np.float32)


class PerceptionBuilder:
    """每隻手各自保留 One Euro 濾波與穩定判定（手消失就重置）"""

    def __init__(self):
        self.filters, self.ang_filters, self.stabs = {}, {}, {}

    def _forget_missing(self, labels):
        for d in (self.filters, self.ang_filters, self.stabs):
            for k in list(d):
                if k not in labels:
                    d.pop(k)

    def build(self, t, w, h, hands_raw, dets, mirror, flip_side=False, check_side=True,
              smooth=SMOOTH_DEFAULT, inst_mock=False):
        cutoff = 5.0 - 4.7 * smooth
        self._forget_missing({l for l, _ in hands_raw})
        hands = []
        for label, lms in hands_raw:
            pts = [(x * w, y * h) for x, y, _ in lms]
            p3 = np.array([(x * w, y * h, z * w) for x, y, z in lms], dtype=float)
            raw_c = palm_center_polygon(pts)
            f = self.filters.setdefault(label, PointFilter(cutoff))
            f.set_cutoff(cutoff)
            c = f(raw_c, t)
            pa = analyze_palm(pts, label, mirror, flip_side, check_side, center=raw_c)
            af = self.ang_filters.setdefault(label, PointFilter(cutoff))
            af.set_cutoff(cutoff)
            u = af(pa["unit"], t)                 # 濾 (cos, sin)，避免 ±180° 跳動
            n = float(np.linalg.norm(u))
            u = u / n if n > 1e-6 else pa["unit"]
            angle = math.degrees(math.atan2(u[1], u[0]))
            valid = all(pa["checks"].values())
            progress, stable = self.stabs.setdefault(label, PalmStabilizer()).update(c, angle, pa["palm_len"], valid)
            hull = cv2.convexHull(np.float32(pts)).reshape(-1, 2)
            hands.append(HandObs(label=label, center_px=np.asarray(c, dtype=float), pts_px=np.asarray(pts),
                                 hull_px=hull, palm_len=pa["palm_len"], angle=angle, checks=pa["checks"],
                                 open_reason=pa["open_reason"], stable=stable, progress=progress,
                                 ready=bool(valid and stable), gesture=classify_grip_gesture(p3),
                                 zone=zone_of(c[0] / w, c[1] / h), hukou_px=pa["hukou"]))
        insts = [inst_obs_from_det(d, w, h) for d in dets]
        return Perception.from_hands(t, w, h, hands, insts, inst_mock=inst_mock)

    def build_mock(self, t, w, h, mouse_px, pressed, angle, dets, inst_mock=False):
        """攝影機打不開：滑鼠 = 掌心；按住左鍵 = 手握住（凸包變大、手勢 fist）"""
        hands = []
        if mouse_px is None:
            self._forget_missing(set())
        else:
            c = np.asarray(mouse_px, dtype=float)
            progress, stable = self.stabs.setdefault("Mock", PalmStabilizer()).update(c, angle, 120.0, True)
            checks = {k: True for k in ("size", "open", "palm_side", "flat", "ortho")}
            hands.append(HandObs(label="Mock", center_px=c, pts_px=None,
                                 hull_px=circle_poly(c, 80.0 if pressed else 18.0), palm_len=120.0, angle=angle,
                                 checks=checks, open_reason="OK", stable=stable, progress=progress,
                                 ready=stable, gesture="fist" if pressed else "open", zone=zone_of(c[0] / w, c[1] / h)))
        insts = [inst_obs_from_det(d, w, h) for d in dets]
        return Perception.from_hands(t, w, h, hands, insts, inst_mock=inst_mock, hand_mock=True)
