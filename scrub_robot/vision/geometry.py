"""影像座標與桌面座標（mm）換算。"""
import math

import cv2
import numpy as np

from scrub_robot.config import *

class TableMap:
    """
    桌面是一個平面 → 影像與桌面之間是 3×3 單應矩陣 H（8 個自由度，4 組對應點即可解）
        s·[x, y, 1]ᵀ = H·[u, v, 1]ᵀ      (u, v) = 正規化影像座標，(x, y) = 桌面 mm
    方向（角度）不能直接套 H，要用「點 + 微小位移」兩點映射後再算 atan2（等同用 H 的 Jacobian）。
    """

    def __init__(self, img_norm, table_mm):
        self.H = cv2.getPerspectiveTransform(np.float32(img_norm), np.float32(table_mm))
        self.Hinv = np.linalg.inv(self.H)

    @staticmethod
    def _apply(H, x, y):
        v = H @ np.array([x, y, 1.0])
        return float(v[0] / v[2]), float(v[1] / v[2])

    def px2mm(self, px, py, w, h):
        return self._apply(self.H, px / w, py / h)

    def mm2px(self, x, y, w, h):
        u, v = self._apply(self.Hinv, x, y)
        return u * w, v * h

    def img_angle_to_mm(self, px, py, ang_yup, w, h, eps=20.0):
        """影像角度（中心座標系：Y 向上、逆時針為正）→ 桌面座標角度 atan2(dy, dx)"""
        a = math.radians(ang_yup)
        x0, y0 = self.px2mm(px, py, w, h)
        x1, y1 = self.px2mm(px + eps * math.cos(a), py - eps * math.sin(a), w, h)
        return math.degrees(math.atan2(y1 - y0, x1 - x0))

    def mm_dir_to_px(self, x, y, yaw, w, h, eps=10.0):
        """桌面上的方向 yaw → 影像像素中的單位向量（y 向下）"""
        p0 = np.array(self.mm2px(x, y, w, h))
        p1 = np.array(self.mm2px(x + eps * math.cos(math.radians(yaw)),
                                 y + eps * math.sin(math.radians(yaw)), w, h))
        d = p1 - p0
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else np.array([1.0, 0.0])
